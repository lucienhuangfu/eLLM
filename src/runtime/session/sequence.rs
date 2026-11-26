use std::sync::Arc;

use tiktoken_rs::CoreBPE;

use crate::mem_mgr::allocator::AlignedBox;
use crate::num_traits::FromNumber;
use crate::operators::send_sync_ptr::SharedMut;
use crate::runtime::loader::{load_tiktoken, ChatTemplate};

#[cfg(target_arch = "x86_64")]
const AVX512_TOKEN_LANES: usize = 8;

fn common_prefix_len_scalar(cached: &[usize], incoming: &[u32]) -> usize {
    cached
        .iter()
        .zip(incoming)
        .take_while(|&(&cached, &incoming)| cached as u32 == incoming)
        .count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn common_prefix_len_avx512(cached: &[usize], incoming: &[u32]) -> usize {
    use std::arch::x86_64::{
        _mm256_loadu_si256, _mm512_cmpneq_epi32_mask, _mm512_cvtepu32_epi64, _mm512_loadu_si512,
    };

    let len = cached.len().min(incoming.len());
    let mut offset = 0;
    while len - offset >= AVX512_TOKEN_LANES {
        // SAFETY: Both slices contain eight readable tokens at offset. Loads allow unaligned addresses.
        let (cached, incoming) = unsafe {
            (
                _mm512_loadu_si512(cached.as_ptr().add(offset).cast()),
                _mm256_loadu_si256(incoming.as_ptr().add(offset).cast()),
            )
        };
        // The even lanes hold the low 32 bits of each token, matching the scalar cast.
        let mismatch = _mm512_cmpneq_epi32_mask(cached, _mm512_cvtepu32_epi64(incoming)) & 0x5555;
        if mismatch != 0 {
            return offset + mismatch.trailing_zeros() as usize / 2;
        }
        offset += AVX512_TOKEN_LANES;
    }

    offset + common_prefix_len_scalar(&cached[offset..], &incoming[offset..])
}

pub struct SlotSequence<T> {
    pub sequences: *mut usize,
    pub slot_temperature: Vec<T>,
    pub slot_count: usize,
    pub slot_capacity: usize,
    pub tokenizer: Arc<CoreBPE>,
    pub chat_template: Arc<ChatTemplate>,
}

impl<T> SlotSequence<T>
where
    T: Copy + FromNumber,
{
    pub fn new(
        sequences: *mut usize,
        slot_count: usize,
        slot_capacity: usize,
        tokenizer_json_path: &str,
        tokenizer_config_json_path: &str,
        chat_template_path: &str,
    ) -> Result<Self, String> {
        let tokenizer =
            load_tiktoken(tokenizer_json_path, tokenizer_config_json_path).map(Arc::new)?;
        let chat_template =
            ChatTemplate::from_model_files(chat_template_path, tokenizer_config_json_path)
                .map(Arc::new)
                .map_err(|e| {
                    format!(
                        "Unable to load chat template from {} or {}: {}",
                        chat_template_path, tokenizer_config_json_path, e
                    )
                })?;

        Ok(Self {
            sequences,
            slot_temperature: vec![T::from_f32(1.0); slot_count],
            slot_count,
            slot_capacity,
            tokenizer,
            chat_template,
        })
    }

    pub fn write_prompts(
        &mut self,
        slot_index: usize,
        messages: &[(&str, &str)],
        temperature: f32,
    ) -> Result<usize, String> {
        let prompt = self
            .chat_template
            .apply_chat_template(messages, true)
            .map_err(|e| format!("Render chat template failed: {}", e))?;
        let tokens = self.tokenizer.encode_with_special_tokens(prompt.as_str());
        let write_len = tokens.len().min(self.slot_capacity);

        let offset = slot_index * self.slot_capacity;

        for (i, id) in tokens[..write_len].iter().enumerate() {
            unsafe {
                *self.sequences.add(offset + i) = *id as usize;
            }
        }

        self.slot_temperature[slot_index] = T::from_f32(temperature);

        println!(
            "Prompt 已通过 tiktoken 写入 SlotSequence Slot {}, 长度: {}, temperature: {}",
            slot_index, write_len, temperature
        );
        Ok(write_len)
    }

    pub fn decode_single_token(&self, slot_index: usize, token_index: usize) -> Option<String> {
        let ids = self.token_ids(slot_index, token_index, token_index + 1);
        if ids.is_empty() {
            return None;
        }
        Some(
            self.tokenizer
                .decode(&ids)
                .unwrap_or_else(|_| String::from("?")),
        )
    }

    pub fn decode_token_span(&self, slot_index: usize, begin: usize, end: usize) -> String {
        let token_ids = self.token_ids(slot_index, begin, end);
        if token_ids.is_empty() {
            return String::new();
        }

        self.tokenizer
            .decode(&token_ids)
            .unwrap_or_else(|_| String::from("Decode error"))
    }

    pub fn token_ids(&self, slot_index: usize, begin: usize, end: usize) -> Vec<u32> {
        self.token_slice(slot_index, begin, end)
            .iter()
            .map(|&id| id as u32)
            .collect()
    }

    pub(super) fn cached_prefix_len(&self, slot_index: usize, end: usize, incoming: &[u32]) -> usize {
        let cached = self.token_slice(slot_index, 0, end);
        #[cfg(target_arch = "x86_64")]
        if cached.len().min(incoming.len()) >= AVX512_TOKEN_LANES
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: AVX-512F support was checked above.
            return unsafe { common_prefix_len_avx512(cached, incoming) };
        }

        common_prefix_len_scalar(cached, incoming)
    }

    fn token_slice(&self, slot_index: usize, begin: usize, end: usize) -> &[usize] {
        let start = slot_index * self.slot_capacity + begin;
        let end = slot_index * self.slot_capacity + end;
        let capacity = self.slot_count * self.slot_capacity;

        if end <= start || end > capacity {
            return &[];
        }

        // SAFETY: The range is within the initialized sequence buffer.
        unsafe { std::slice::from_raw_parts(self.sequences.add(start), end - start) }
    }

    pub fn tokenize_messages(&self, messages: &[(&str, &str)]) -> Result<Vec<u32>, String> {
        let prompt = self
            .chat_template
            .apply_chat_template(messages, true)
            .map_err(|e| format!("Render chat template failed: {}", e))?;
        let tokens = self.tokenizer.encode_with_special_tokens(prompt.as_str());
        Ok(tokens)
    }

    pub fn write_tokens_at(
        &mut self,
        slot_index: usize,
        start_pos: usize,
        tokens: &[u32],
        temperature: f32,
    ) -> Result<usize, String> {
        let max_write = self.slot_capacity.saturating_sub(start_pos);
        let write_len = tokens.len().min(max_write);

        let offset = slot_index * self.slot_capacity + start_pos;

        for (i, id) in tokens[..write_len].iter().enumerate() {
            unsafe {
                *self.sequences.add(offset + i) = *id as usize;
            }
        }

        self.slot_temperature[slot_index] = T::from_f32(temperature);

        Ok(write_len)
    }
}

unsafe impl<T> Send for SlotSequence<T> where T: Send + Copy + FromNumber {}
unsafe impl<T> Sync for SlotSequence<T> where T: Sync + Copy + FromNumber {}

pub fn build_slot_sequence(
    model_dir: &str,
    slot_count: usize,
    slot_capacity: usize,
) -> Result<(AlignedBox<usize>, Arc<SharedMut<SlotSequence<f16>>>), Box<dyn std::error::Error>> {
    let tokenizer_path = format!("{}/tokenizer.json", model_dir);
    let tokenizer_config_path = format!("{}/tokenizer_config.json", model_dir);
    let chat_template_path = format!("{}/chat_template.jinja", model_dir);

    let sequences_capacity = slot_capacity * slot_count;
    let sequences_box = AlignedBox::allocate_init(sequences_capacity, 0);
    let sequences_ptr = sequences_box.as_mut_ptr();

    let slot_sequences = SlotSequence::<f16>::new(
        sequences_ptr,
        slot_count,
        slot_capacity,
        &tokenizer_path,
        &tokenizer_config_path,
        &chat_template_path,
    )
    .map_err(|e| format!("failed to create slot sequence: {}", e))?;

    Ok((sequences_box, Arc::new(SharedMut::new(slot_sequences))))
}
