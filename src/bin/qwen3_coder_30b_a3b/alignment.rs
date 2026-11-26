use std::fs;
use std::path::Path;

use ellm::mem_mgr::mem_pool::GlobalMemPool;
use ellm::operators::operator::Operator;
use ellm::runtime::{Scheduler, SlotState};
use ellm::transformer::config::Config;

/// Execute the normal graph in schedule order with one worker so shared
/// activation buffers can be captured before their next writer.
pub fn dump_prefill(
    directory: &Path,
    scheduler: &Scheduler,
    operators: &[Operator<f16>],
    config: &Config,
    prompt_len: usize,
) -> anyhow::Result<()> {
    fs::create_dir_all(directory)?;
    let hidden_size = config.hidden_size;
    let layer_count = config.num_hidden_layers;
    let q_width = config.num_attention_heads * config.head_dim;
    let kv_width = config.num_key_value_heads * config.head_dim;
    anyhow::ensure!(scheduler.schedule_batch(), "missing prefill work");
    scheduler.with_task(|task| {
        anyhow::ensure!(
            task.prefill_size == prompt_len && task.decode_size == 0 && task.lift_size == 1,
            "expected one complete prompt with one sampled row"
        );

        let (mut layer, mut after_attention) = (0, false);
        let mut saw_final_norm = false;
        for operator in operators {
            scheduler
                .slot_list()
                .with_mut(|slots: &mut Vec<SlotState>| {
                    operator.run(
                        task.prefill_size,
                        task.decode_size,
                        task.lift_size,
                        task.total_size,
                        1,
                        0,
                        &task.slices,
                        slots,
                    );
                });
            // Last-layer attention output and its consumers operate on lifted rows.
            let output_row = if layer + 1 == layer_count {
                0
            } else {
                prompt_len - 1
            };
            let prefix = format!("layer{layer:02}");
            match operator {
                Operator::LookupRMSMap(_) => {
                    dump(
                        directory,
                        "output_normal",
                        "first_layer_norm_rows",
                        0,
                        prompt_len * hidden_size,
                    )?;
                    dump(
                        directory,
                        "output_hidden",
                        "embeddings",
                        prompt_len - 1,
                        hidden_size,
                    )?;
                    dump(
                        directory,
                        "output_normal",
                        &format!("{prefix}_post_input_norm"),
                        prompt_len - 1,
                        hidden_size,
                    )?;
                }
                Operator::MatMul3(_) if layer == 0 => {
                    for (name, key, width) in [
                        ("self_attn.q_proj.output", "first_layer_q", q_width),
                        (
                            "model.layers.0.self_attn.k_proj.output",
                            "first_layer_k",
                            kv_width,
                        ),
                        (
                            "model.layers.0.self_attn.v_proj.output",
                            "first_layer_v",
                            kv_width,
                        ),
                    ] {
                        dump(directory, name, key, 0, prompt_len * width)?;
                    }
                }
                Operator::Attention(_) if layer == 0 => {
                    dump(
                        directory,
                        "self_attn.attn_output.output",
                        "first_layer_context",
                        0,
                        prompt_len * q_width,
                    )?;
                }
                Operator::RMSMap(_) if layer == layer_count => {
                    dump(
                        directory,
                        "model.norm_hidden.output",
                        "final_norm",
                        0,
                        hidden_size,
                    )?;
                    saw_final_norm = true;
                }
                Operator::RMSMap(_) if after_attention => {
                    dump(
                        directory,
                        "post_attention_layernorm.output",
                        &format!("{prefix}_post_attn_norm"),
                        output_row,
                        hidden_size,
                    )?;
                }
                Operator::RMSMap(_) => {
                    dump(
                        directory,
                        "input_layernorm.output",
                        &format!("{prefix}_post_input_norm"),
                        prompt_len - 1,
                        hidden_size,
                    )?;
                }
                Operator::MatMulAdd(_) => {
                    dump(
                        directory,
                        "self_attn",
                        &format!("{prefix}_attention_residual"),
                        output_row,
                        hidden_size,
                    )?;
                    after_attention = true;
                }
                Operator::ExpertMergeAdd(_) => {
                    anyhow::ensure!(
                        after_attention,
                        "missing attention projection in layer {layer}"
                    );
                    dump(
                        directory,
                        "mlp.output.output",
                        &format!("{prefix}_output"),
                        output_row,
                        hidden_size,
                    )?;
                    layer += 1;
                    after_attention = false;
                }
                _ => {}
            }
        }
        anyhow::ensure!(
            layer == layer_count && saw_final_norm,
            "incomplete Qwen3-MoE graph trace"
        );
        anyhow::ensure!(
            scheduler
                .slot_list()
                .with(|slots| slots[0].next_sequence_index == prompt_len + 1),
            "prefill did not write exactly one sampled token"
        );
        Ok(())
    })
}

fn dump(
    directory: &Path,
    name: &str,
    file_key: &str,
    row: usize,
    width: usize,
) -> anyhow::Result<()> {
    // The only executing worker has completed the operator that writes this row.
    let values = f16::with_global(|pool| unsafe { pool.snapshot(name, row * width, width) })
        .ok_or_else(|| anyhow::anyhow!("missing {name} row {row} while dumping {file_key}"))?;
    let bytes: Vec<_> = values.into_iter().flat_map(f16::to_le_bytes).collect();
    fs::write(directory.join(format!("rust_{file_key}.bin")), bytes)?;
    Ok(())
}
