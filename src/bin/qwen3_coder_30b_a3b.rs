#![feature(f16)]

#[path = "qwen3_coder_30b_a3b/alignment.rs"]
mod alignment;

use ellm::config::GenerationConfig;
use ellm::mem_mgr::allocator::AlignedBox;
use ellm::mem_mgr::mem_pool::GlobalMemPool;
use ellm::operators::send_sync_ptr::SharedMut;
use ellm::runtime::loader::load_tiktoken;
use ellm::runtime::loader::ChatTemplate;
use ellm::runtime::loader::SafeTensorsLoader;
use ellm::runtime::{ExecutorPool, Phase, Scheduler, SlotSequence, SlotState};
use ellm::tensor::GlobalOperatorQueue;
use ellm::transformer::config::Config;
use ellm::transformer::model::Model;
use ellm::transformer::rope::RotaryEmbedding;
use std::env;
use std::fs::{OpenOptions, TryLockError};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn parse_env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(default)
}

fn parse_env_bool(name: &str) -> bool {
    env::var(name)
        .ok()
        .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

fn unix_timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or(0)
}

fn log_timing(label: &str, start: Instant) {
    eprintln!(
        "{label}: {:.3}s ts_ms={}",
        start.elapsed().as_secs_f64(),
        unix_timestamp_ms()
    );
}

fn physical_core_thread_limit(requested_thread_num: usize) -> usize {
    let all_core_ids = core_affinity::get_core_ids().unwrap_or_default();
    let physical_core_count = all_core_ids
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 0)
        .count();

    if physical_core_count == 0 {
        requested_thread_num.max(1)
    } else {
        requested_thread_num.min(physical_core_count).max(1)
    }
}

fn main() {
    let process_lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open("/tmp/ellm_qwen3_coder_30b_a3b.lock")
        .expect("open Qwen inference lock");
    match process_lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            eprintln!("qwen3_coder_30b_a3b is already running");
            std::process::exit(1);
        }
        Err(TryLockError::Error(error)) => panic!("lock Qwen inference: {error}"),
    }

    let batch_size = parse_env_usize("ELLM_BATCH", 3);
    let max_output_tokens: usize = parse_env_usize("ELLM_MAX_OUTPUT_TOKENS", 128);
    let model_dir = "models/Qwen3-Coder-30B-A3B-Instruct";
    let program_start = Instant::now();

    let config = Config::load_from_file(format!("{}/config.json", model_dir)).unwrap();
    let gen_cfg =
        GenerationConfig::load_from_file(format!("{}/generation_config.json", model_dir)).ok();

    let tokenizer_path = format!("{}/tokenizer.json", model_dir);
    let tokenizer_config_path = format!("{}/tokenizer_config.json", model_dir);
    let chat_template_path = format!("{}/chat_template.jinja", model_dir);

    let chat_template = ChatTemplate::from_model_files(&chat_template_path, &tokenizer_config_path)
        .ok()
        .unwrap();
    let tokenizer = load_tiktoken(&tokenizer_path, &tokenizer_config_path).unwrap();

    let default_prompts = [
        "Write a Rust function that implements a thread-safe LRU cache.",
        "Explain how to implement a zero-copy parser in Rust using slices and references.",
        "Write a Python async function that fetches data from multiple APIs concurrently with rate limiting.",
    ];
    let env_prompt = env::var("ELLM_PROMPT").ok();
    let mut prompts = Vec::with_capacity(batch_size);
    for slot in 0..batch_size {
        if let Some(prompt) = env_prompt.as_deref() {
            prompts.push(prompt.to_string());
        } else {
            prompts.push(default_prompts[slot % default_prompts.len()].to_string());
        }
    }

    let mut all_input_lens = Vec::new();
    for prompt in &prompts {
        let rendered = chat_template
            .apply_chat_template(&[("user", prompt.as_str())], true)
            .unwrap();
        let ids = tokenizer.encode_with_special_tokens(&rendered);
        all_input_lens.push(ids.len());
    }

    let total_input: usize = all_input_lens.iter().sum();
    let max_input: usize = all_input_lens.iter().copied().max().unwrap();
    let sequence_length = max_input
        .checked_add(max_output_tokens)
        .expect("prompt and output lengths overflow");
    assert!(
        sequence_length <= config.max_position_embeddings,
        "Prompt and output budget exceed the model context length"
    );
    let chunk_size = parse_env_usize("ELLM_CHUNK_SIZE", total_input).clamp(batch_size, total_input);
    let alignment_dir = env::var_os("ELLM_DUMP_PREFILL");
    if alignment_dir.is_some() {
        assert!(
            batch_size == 1 && chunk_size == total_input && max_output_tokens == 1,
            "ELLM_DUMP_PREFILL requires one slot, a complete prefill and a one-token budget"
        );
    }

    eprintln!("Loading local weights from {model_dir}");
    let params = SafeTensorsLoader::new(model_dir)
        .unwrap()
        .load_all_weights_f16_aligned_parallel()
        .unwrap();
    f16::init_global_strict_aligned(params);
    log_timing("load_weights", program_start);

    let position_vec = RotaryEmbedding::new(
        config.head_dim,
        config.rotary_dim,
        config.max_position_embeddings,
        config.rope_theta as f32,
        config.rope_scaling.clone(),
    )
    .forward::<f16>();

    let eos_ids = gen_cfg
        .as_ref()
        .and_then(|cfg| cfg.eos_token_id_list.as_ref())
        .filter(|ids| !ids.is_empty())
        .unwrap_or(&config.eos_token_ids);

    let sequences_capacity = sequence_length * batch_size;
    let sequences_box = AlignedBox::allocate_init(sequences_capacity, 0usize);
    let sequences_ptr = sequences_box.as_mut_ptr();

    let mut slot_seq = SlotSequence::<f16>::new(
        sequences_ptr,
        batch_size,
        sequence_length,
        &tokenizer_path,
        &tokenizer_config_path,
        &chat_template_path,
    )
    .unwrap();

    let mut written_lengths = Vec::new();
    for (slot, prompt) in prompts.iter().enumerate().take(batch_size) {
        let write_len = slot_seq
            .write_prompts(slot, &[("user", prompt.as_str())], 1.0)
            .unwrap();
        written_lengths.push(write_len);
    }

    let top_k = gen_cfg.as_ref().and_then(|g| g.top_k).unwrap_or(1);
    let top_k_simd = gen_cfg.as_ref().map_or_else(
        || GenerationConfig::resolved_top_k_simd_static::<f16>(top_k),
        |cfg| cfg.resolved_top_k_simd::<f16>(top_k),
    );
    let top_p = gen_cfg.as_ref().and_then(|g| g.top_p).unwrap_or(1.0) as f32;
    let min_p: f32 = 0.0;
    let do_sample = !parse_env_bool("ELLM_GREEDY")
        && gen_cfg.as_ref().and_then(|g| g.do_sample).unwrap_or(false);
    let requested_thread_num = parse_env_usize(
        "ELLM_THREAD_NUM",
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    );
    let thread_num = if alignment_dir.is_some() {
        1
    } else if parse_env_bool("ELLM_ALLOW_LOGICAL_THREADS") {
        requested_thread_num.max(1)
    } else {
        physical_core_thread_limit(requested_thread_num)
    };
    eprintln!("threads: {thread_num}, input tokens: {all_input_lens:?}, chunk: {chunk_size}");

    let mut model = Model::<f16>::with_sampling(
        &config,
        position_vec,
        chunk_size,
        sequence_length,
        batch_size,
        top_k,
        top_k_simd,
        top_p as f16,
        min_p as f16,
        do_sample,
        eos_ids.clone(),
    );
    model.set_thread_num(thread_num);
    let (_indices, _values) = model.forward(sequences_ptr, slot_seq.slot_temperature.as_mut_ptr());
    log_timing("build_graph", program_start);

    let slot_list: Vec<SlotState> = written_lengths
        .iter()
        .map(|&len| {
            let mut s = SlotState::idle();
            s.start_prefill(0, len);
            s
        })
        .collect();
    let slot_list_arc = Arc::new(SharedMut::new(slot_list));
    let batch_scheduler = Arc::new(Scheduler::new(
        batch_size,
        chunk_size,
        thread_num,
        Arc::clone(&slot_list_arc),
    ));
    let trace_lift = parse_env_bool("ELLM_TRACE_LIFT").then(|| Arc::clone(&batch_scheduler));
    let operators = f16::take_operator_queue();
    if let Some(directory) = alignment_dir {
        alignment::dump_prefill(
            std::path::Path::new(&directory),
            &batch_scheduler,
            &operators,
            &config,
            total_input,
        )
        .expect("dump prefill activations");
        let ids = slot_seq.token_ids(0, 0, total_input + 1);
        std::fs::write(
            std::path::Path::new(&directory).join("rust_token_ids.json"),
            serde_json::to_vec(&ids).unwrap(),
        )
        .expect("write alignment token IDs");
        return;
    }
    let worker_pool = ExecutorPool::new(operators, batch_scheduler, thread_num);

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512fp16"))]
    ellm::kernel::x86_64::f16_512::flash_attention::reset_attention_kernel_profile();
    let start = Instant::now();
    let first_token = AtomicBool::new(false);
    worker_pool.run_until(|| {
        if let Some(scheduler) = &trace_lift {
            scheduler.with_task(|task| {
                if task.prefill_size == 0 {
                    return;
                }
                let lifted_rows: Vec<_> = task
                    .slices
                    .iter()
                    .filter(|slice| slice.last_token_flag)
                    .map(|slice| {
                        (
                            slice.batch_index,
                            slice.token_start_index + slice.length - 1,
                            slice.lift_index,
                        )
                    })
                    .collect();
                eprintln!(
                    "lift batch: prefill={} decode={} total={} lift={} (slot, source, destination)={lifted_rows:?}",
                    task.prefill_size, task.decode_size, task.total_size, task.lift_size
                );
            });
        }
        slot_list_arc.with_mut(|slots| {
            for (slot, &input_len) in slots.iter_mut().zip(&written_lengths) {
                let generated = slot.next_sequence_index.saturating_sub(input_len);
                if generated > 0 && !first_token.swap(true, Ordering::Relaxed) {
                    log_timing("first_token", start);
                }
                if generated >= max_output_tokens {
                    slot.phase = Phase::Eos;
                }
            }
            slots.iter().all(|slot| slot.phase == Phase::Eos)
        })
    });
    let elapsed = start.elapsed();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512fp16"))]
    ellm::kernel::x86_64::f16_512::flash_attention::print_attention_kernel_profile("generation");

    let trace_tokens = parse_env_bool("ELLM_TRACE_TOKEN_IDS");
    slot_list_arc.with(|slots| {
        for (slot, record) in slots.iter().enumerate() {
            let input_len = written_lengths[slot];
            let mut ids = slot_seq.token_ids(slot, input_len, record.next_sequence_index);
            if trace_tokens {
                eprintln!(
                    "ELLM_TOKEN_IDS {}",
                    serde_json::json!({
                        "slot": slot,
                        "input_ids": slot_seq.token_ids(slot, 0, input_len),
                        "generated_token_ids": &ids,
                    })
                );
            }
            if ids
                .last()
                .is_some_and(|&id| eos_ids.contains(&(id as usize)))
            {
                ids.pop();
            }
            let bytes = tokenizer
                .decode_bytes(&ids)
                .expect("decode generated tokens");
            let text = String::from_utf8_lossy(&bytes);
            println!("Slot {slot}: {} tokens\n{text}\n", ids.len());
        }
    });

    eprintln!(
        "generate: {:.3}s ts_ms={}",
        elapsed.as_secs_f64(),
        unix_timestamp_ms()
    );
    log_timing("total", program_start);
}
