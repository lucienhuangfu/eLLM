//! 3D M-RoPE for the Qwen3.5 text decoder (modeling_qwen3_5.py L139-L203, L1316-L1577).
//!
//! Interleaved recomposition (NOT Qwen2-VL block sections): starting from the T axis,
//! H overwrites pair indices `slice(1, mrope_section[1]*3, 3)` and W overwrites
//! `slice(2, mrope_section[2]*3, 3)` (py L194-L203), default section [11, 11, 10].
//! Partial rotary: only `rotary_dim` of `head_dim` rotates, tail pairs are identity.
//!
//! Thin variant over the shared axis core: only the interleaved pair->axis map and
//! the 3D position planning (vision grids / rope_index / decode deltas) live here.

use std::collections::HashMap;

use super::axis;
use crate::num_traits::FromNumber;
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct MropeEmbedding {
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub max_position: usize,
    pub mrope_section: [usize; 3],
    axis_table: Vec<f32>,
    pair_axis: Vec<u8>,
}

impl MropeEmbedding {
    /// `rope_parameters` supplies `mrope_section` (default [11, 11, 10], py L155);
    /// `rope_scaling` is passed through to one_d (yarn supported for free).
    pub fn new(
        head_dim: usize,
        rotary_dim: usize,
        max_position: usize,
        theta: f32,
        rope_scaling: Option<HashMap<String, Value>>,
        rope_parameters: Option<HashMap<String, Value>>,
    ) -> Self {
        debug_assert!(rotary_dim % 2 == 0 && head_dim % 2 == 0);
        debug_assert!(rotary_dim <= head_dim);
        let pairs = rotary_dim / 2;
        let mrope_section = parse_mrope_section(rope_parameters.as_ref());
        assert_eq!(
            mrope_section.iter().sum::<usize>(),
            pairs,
            "mrope_section {mrope_section:?} must sum to rotary_dim/2 = {pairs}"
        );

        let axis_table = axis::build_axis_table(rotary_dim, max_position, theta, rope_scaling);
        let pair_axis = build_pair_axis(&mrope_section, pairs);

        Self {
            head_dim,
            rotary_dim,
            max_position,
            mrope_section,
            axis_table,
            pair_axis,
        }
    }

    /// Build the per-token rope table `[N, head_dim]` (interleaved cos/sin pairs,
    /// identity tail for partial rotary). `position_ids` rows are (t, h, w); pure
    /// gather, no trig. Layout is one_d-compatible so the existing text apply consumes it.
    pub fn forward<T: FromNumber>(&self, position_ids: &[[usize; 3]]) -> Vec<T> {
        axis::gather_table(
            &self.axis_table,
            self.rotary_dim,
            self.head_dim,
            &self.pair_axis,
            position_ids,
        )
    }
}

/// Read `mrope_section` from rope_parameters, default [11, 11, 10] (py L155).
fn parse_mrope_section(rope_parameters: Option<&HashMap<String, Value>>) -> [usize; 3] {
    let Some(params) = rope_parameters else {
        return [11, 11, 10];
    };
    let Some(arr) = params.get("mrope_section").and_then(|v| v.as_array()) else {
        return [11, 11, 10];
    };
    assert_eq!(arr.len(), 3, "mrope_section must have exactly 3 entries");
    let mut section = [0usize; 3];
    for (slot, value) in section.iter_mut().zip(arr) {
        *slot = value
            .as_u64()
            .expect("mrope_section entries must be non-negative integers") as usize;
    }
    section
}

/// Interleaved pair->axis map, verbatim py recomposition_frequencies (L194-L203):
/// base is T (axis 0); H overwrites idx in slice(1, section[1]*3, 3), W overwrites
/// idx in slice(2, section[2]*3, 3), truncated to the available pair count.
fn build_pair_axis(section: &[usize; 3], pairs: usize) -> Vec<u8> {
    let mut map = vec![0u8; pairs];
    for axis in 1..3 {
        let length = section[axis] * 3;
        let mut idx = axis;
        while idx < length && idx < pairs {
            map[idx] = axis as u8;
            idx += 3;
        }
    }
    map
}

/// 3D positional indices for one image/video segment (py get_vision_position_ids L1316-L1366).
///
/// LLM grid = grid_thw divided by merge sizes; meshgrid in `ij` order flattened t -> h -> w.
/// Temporal positions are quantized by `time_interval` (truncating, torch `.long()`) BEFORE
/// adding `start_position`; h/w are offset directly.
pub fn vision_position_ids(
    start_position: usize,
    grid_thw: [usize; 3],
    temp_merge_size: usize,
    spatial_merge_size: usize,
    time_interval: f32,
) -> Vec<[usize; 3]> {
    debug_assert!(temp_merge_size > 0 && spatial_merge_size > 0);
    let llm_grid_t = grid_thw[0] / temp_merge_size;
    let llm_grid_h = grid_thw[1] / spatial_merge_size;
    let llm_grid_w = grid_thw[2] / spatial_merge_size;

    let mut out = Vec::with_capacity(llm_grid_t * llm_grid_h * llm_grid_w);
    for t in 0..llm_grid_t {
        // (arange(t) * time_interval).long() truncates toward zero; coords are non-negative.
        let pt = (t as f32 * time_interval) as usize + start_position;
        for h in 0..llm_grid_h {
            for w in 0..llm_grid_w {
                out.push([pt, h + start_position, w + start_position]);
            }
        }
    }
    out
}

/// M-RoPE position planning for a batch (py get_rope_index L1368-L1459, full semantics).
///
/// - video grids are first split per temporal frame (`repeat_interleave` by t, then t=1)
///   because Qwen3.5 separates video frames with timestamps;
/// - attention_mask filters padding before grouping; masked output slots stay [0, 0, 0];
/// - consecutive mm_token_type_ids runs: text (0) gets equal axes arange+current_pos;
///   image (1) / video (2) consume the next grid from the shared per-modality iterators
///   and advance the cursor by max(gh, gw)/spatial_merge_size;
/// - per-sequence delta = max(position) + 1 - valid_length.
///
/// Returns (position_ids per batch row of original seq_len, mrope_position_deltas).
pub fn rope_index(
    input_ids: &[Vec<i64>],
    mm_token_type_ids: &[Vec<u8>],
    image_grid_thw: &[[usize; 3]],
    video_grid_thw: &[[usize; 3]],
    attention_mask: Option<&[Vec<bool>]>,
    spatial_merge_size: usize,
) -> (Vec<Vec<[usize; 3]>>, Vec<isize>) {
    assert_eq!(input_ids.len(), mm_token_type_ids.len());
    debug_assert!(spatial_merge_size > 0);
    if let Some(mask) = attention_mask {
        assert_eq!(mask.len(), input_ids.len());
    }

    // Split video grids into per-frame grids (py L1403-L1405).
    let mut video_frames: Vec<[usize; 3]> = Vec::new();
    for &[t, h, w] in video_grid_thw {
        for _ in 0..t {
            video_frames.push([1, h, w]);
        }
    }

    let mut image_cursor = 0usize;
    let mut video_cursor = 0usize;
    let mut batch_positions = Vec::with_capacity(input_ids.len());
    let mut deltas = Vec::with_capacity(input_ids.len());

    for (batch_idx, ids) in input_ids.iter().enumerate() {
        let seq_len = ids.len();
        let types = &mm_token_type_ids[batch_idx];
        assert_eq!(types.len(), seq_len);
        let mask = attention_mask.map(|m| &m[batch_idx]);
        if let Some(m) = mask {
            assert_eq!(m.len(), seq_len);
        }

        // Filter padding (py L1423-L1425).
        let valid_types: Vec<u8> = types
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask.map_or(true, |m| m[i]))
            .map(|(_, &ty)| ty)
            .collect();

        let mut current_pos = 0usize;
        let mut llm_positions: Vec<[usize; 3]> = Vec::new();
        let mut run_start = 0usize;
        while run_start < valid_types.len() {
            let modality = valid_types[run_start];
            let mut run_end = run_start + 1;
            while run_end < valid_types.len() && valid_types[run_end] == modality {
                run_end += 1;
            }
            let run_len = run_end - run_start;

            if modality == 0 {
                // text: three equal axes arange + current_pos (py L1438-L1443)
                for i in 0..run_len {
                    let p = current_pos + i;
                    llm_positions.push([p, p, p]);
                }
                current_pos += run_len;
            } else {
                // image == 1, video == 2: consume next grid (py L1445-L1451)
                let grid = match modality {
                    1 => {
                        assert!(image_cursor < image_grid_thw.len(), "image grids exhausted");
                        let g = image_grid_thw[image_cursor];
                        image_cursor += 1;
                        g
                    }
                    2 => {
                        assert!(
                            video_cursor < video_frames.len(),
                            "video frame grids exhausted"
                        );
                        let g = video_frames[video_cursor];
                        video_cursor += 1;
                        g
                    }
                    other => panic!("unknown mm_token_type_id {other}"),
                };
                let vision_ids = vision_position_ids(current_pos, grid, 1, spatial_merge_size, 1.0);
                debug_assert_eq!(vision_ids.len(), run_len);
                llm_positions.extend_from_slice(&vision_ids);
                current_pos += grid[1].max(grid[2]) / spatial_merge_size;
            }
            run_start = run_end;
        }

        assert!(!llm_positions.is_empty(), "empty valid sequence");
        let max_pos = llm_positions
            .iter()
            .flat_map(|p| p.iter())
            .copied()
            .max()
            .unwrap();
        deltas.push(max_pos as isize + 1 - valid_types.len() as isize);

        // Scatter back to original slots; masked positions stay zero (py L1453-L1456).
        let mut row = vec![[0usize; 3]; seq_len];
        let mut it = llm_positions.into_iter();
        for (i, slot) in row.iter_mut().enumerate() {
            if mask.map_or(true, |m| m[i]) {
                *slot = it.next().unwrap();
            }
        }
        batch_positions.push(row);
    }

    (batch_positions, deltas)
}

/// Incremental-decode extrapolation (py compute_3d_position_ids L1563-L1573, no-mask path):
/// three equal axes `past_len + arange(seq_len) + rope_delta`.
pub fn decode_position_ids(past_len: usize, seq_len: usize, rope_delta: isize) -> Vec<[usize; 3]> {
    (0..seq_len)
        .map(|i| {
            let p = (past_len + i) as isize + rope_delta;
            debug_assert!(p >= 0, "decode position must be non-negative");
            let p = p as usize;
            [p, p, p]
        })
        .collect()
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::transformer::rope::RotaryEmbedding;
    use serde_json::json;

    fn section_params(section: [usize; 3]) -> HashMap<String, Value> {
        let mut params = HashMap::new();
        params.insert("mrope_section".to_string(), json!(section));
        params
    }

    /// Golden gate: with t=h=w the M-RoPE table must bit-match the one_d table
    /// (M-RoPE degenerates to 1D when all axes share the coordinate).
    #[test]
    fn test_pure_text_bit_matches_one_d() {
        let (head_dim, rotary_dim, max_pos, theta) = (16, 8, 6, 10000.0f32);
        let rope = MropeEmbedding::new(
            head_dim,
            rotary_dim,
            max_pos,
            theta,
            None,
            Some(section_params([2, 1, 1])),
        );
        let positions: Vec<[usize; 3]> = (0..max_pos).map(|i| [i, i, i]).collect();
        let got = rope.forward::<f32>(&positions);
        let expect =
            RotaryEmbedding::new(head_dim, rotary_dim, max_pos, theta, None).forward::<f32>();
        assert_eq!(got, expect);
    }

    #[test]
    fn test_default_section_is_stride3_interleave() {
        let rope = MropeEmbedding::new(256, 64, 8, 10000.0, None, None);
        assert_eq!(rope.mrope_section, [11, 11, 10]);
        // [11,11,10] over 32 pairs: T keeps 0,3,..,30; H 1,4,..,31; W 2,5,..,29
        for (j, &axis) in rope.pair_axis.iter().enumerate() {
            assert_eq!(axis as usize, j % 3, "pair {j}");
        }
    }

    /// Naive py-style reference: materialize freq[3][pairs] axis markers, then
    /// recompose by overwriting slices exactly as py L194-L203 does.
    fn py_pair_axis_reference(section: &[usize; 3], pairs: usize) -> Vec<u8> {
        let freq: Vec<Vec<u8>> = (0..3).map(|axis| vec![axis as u8; pairs]).collect();
        let mut freqs_thw = freq[0].clone();
        for axis in 1..3 {
            let length = section[axis] * 3;
            let idx: Vec<usize> = (axis..length).step_by(3).filter(|&i| i < pairs).collect();
            for i in idx {
                freqs_thw[i] = freq[axis][i];
            }
        }
        freqs_thw
    }

    #[test]
    fn test_pair_axis_matches_py_recomposition_non_uniform() {
        let cases = [
            [12usize, 10, 10],
            [11, 11, 10],
            [16, 8, 8],
            [10, 12, 10],
            [32, 0, 0],
        ];
        for section in cases {
            let pairs: usize = section.iter().sum();
            let got = build_pair_axis(&section, pairs);
            let expect = py_pair_axis_reference(&section, pairs);
            assert_eq!(got, expect, "section {section:?}");
        }
    }

    #[test]
    fn test_pair_axis_matches_py_recomposition_random_sections() {
        // deterministic LCG pseudo-random non-uniform sections summing to pairs
        let mut state = 0x9E3779B9u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for pairs in [4usize, 8, 32, 64] {
            for _ in 0..20 {
                let a = (next() % (pairs as u32 + 1)) as usize;
                let b = (next() % ((pairs - a) as u32 + 1)) as usize;
                let section = [a, b, pairs - a - b];
                let got = build_pair_axis(&section, pairs);
                let expect = py_pair_axis_reference(&section, pairs);
                assert_eq!(got, expect, "section {section:?} pairs {pairs}");
            }
        }
    }

    #[test]
    fn test_forward_interleaved_axis_selection() {
        // section [2,1,1], rotary_dim=8 (4 pairs): map = [0,1,2,0]
        let rope = MropeEmbedding::new(8, 8, 8, 10000.0, None, Some(section_params([2, 1, 1])));
        assert_eq!(rope.pair_axis, vec![0, 1, 2, 0]);
        let table = rope.forward::<f32>(&[[1, 2, 3]]);
        let axis_table = axis::build_axis_table(8, 8, 10000.0, None);
        // pair j reads coordinate of axis pair_axis[j]
        let coords = [1usize, 2, 3];
        for j in 0..4 {
            let coord = coords[rope.pair_axis[j] as usize];
            assert_eq!(table[2 * j], axis_table[coord * 8 + 2 * j]);
            assert_eq!(table[2 * j + 1], axis_table[coord * 8 + 2 * j + 1]);
        }
    }

    #[test]
    fn test_rope_index_pure_text() {
        let ids = vec![vec![7i64; 5]];
        let types = vec![vec![0u8; 5]];
        let (pos, deltas) = rope_index(&ids, &types, &[], &[], None, 2);
        let expect: Vec<[usize; 3]> = (0..5).map(|i| [i, i, i]).collect();
        assert_eq!(pos[0], expect);
        assert_eq!(deltas, vec![0]);
    }

    #[test]
    fn test_rope_index_single_image_golden_blog_sample() {
        // blog golden sample: grid [1,86,128], merge 2 -> 43*64 = 2752 vision tokens
        let n_vision = 43 * 64;
        let mut types = vec![0u8; 2];
        types.extend(std::iter::repeat(1u8).take(n_vision));
        types.extend_from_slice(&[0, 0, 0]);
        let ids = vec![vec![0i64; types.len()]];
        let (pos, deltas) = rope_index(&ids, &[types], &[[1, 86, 128]], &[], None, 2);
        let row = &pos[0];
        assert_eq!(row[0], [0, 0, 0]);
        assert_eq!(row[1], [1, 1, 1]);
        // vision starts at 2: t=2, h/w in 2..=44 / 2..=65
        assert_eq!(row[2], [2, 2, 2]);
        assert_eq!(row[2 + n_vision - 1], [2, 44, 65]);
        // cursor advanced by max(86,128)/2 = 64 -> trailing text 66,67,68
        assert_eq!(row[2 + n_vision], [66, 66, 66]);
        assert_eq!(row[4 + n_vision], [68, 68, 68]);
        // delta = max(68) + 1 - (2 + 2752 + 3)
        assert_eq!(deltas, vec![69 - 2757]);
    }

    #[test]
    fn test_rope_index_multi_image_grid_order() {
        // two images consumed in order from the shared iterator
        let types = vec![
            0u8, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
        ];
        let ids = vec![vec![0i64; types.len()]];
        let grids = [[1usize, 4, 4], [1, 8, 8]];
        let (pos, deltas) = rope_index(&ids, &[types], &grids, &[], None, 2);
        let row = &pos[0];
        assert_eq!(row[0], [0, 0, 0]);
        // image 1: llm 2x2, start 1
        assert_eq!(row[1], [1, 1, 1]);
        assert_eq!(row[4], [1, 2, 2]);
        // cursor 1 + 2 = 3 -> text at 3
        assert_eq!(row[5], [3, 3, 3]);
        // image 2: llm 4x4, start 4
        assert_eq!(row[6], [4, 4, 4]);
        assert_eq!(row[21], [4, 7, 7]);
        // cursor 4 + 4 = 8 -> text at 8
        assert_eq!(row[22], [8, 8, 8]);
        assert_eq!(deltas, vec![9 - 23]);
    }

    #[test]
    fn test_rope_index_video_timestamp_split() {
        // video grid [2,4,4] splits into two [1,4,4] frames; timestamps are text runs
        let types = vec![0u8, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0];
        let ids = vec![vec![0i64; types.len()]];
        let (pos, deltas) = rope_index(&ids, &[types], &[], &[[2, 4, 4]], None, 2);
        let row = &pos[0];
        assert_eq!(row[0], [0, 0, 0]);
        // frame 1: llm 2x2, start 1 -> t=1, h/w 1..=2
        assert_eq!(row[1], [1, 1, 1]);
        assert_eq!(row[4], [1, 2, 2]);
        // cursor 1 + 2 = 3 -> timestamp text at 3
        assert_eq!(row[5], [3, 3, 3]);
        // frame 2: start 4 -> t=4, h/w 4..=5
        assert_eq!(row[6], [4, 4, 4]);
        assert_eq!(row[9], [4, 5, 5]);
        // cursor 4 + 2 = 6 -> trailing text
        assert_eq!(row[10], [6, 6, 6]);
        assert_eq!(deltas, vec![7 - 11]);
    }

    #[test]
    fn test_rope_index_attention_mask_filtering() {
        let ids = vec![vec![0i64; 6]];
        let types = vec![vec![9u8, 0, 1, 0, 9, 9]]; // padded slots carry garbage types
        let mask = vec![vec![false, true, true, true, false, false]];
        let (pos, deltas) = rope_index(&ids, &types, &[[1, 2, 2]], &[], Some(&mask), 2);
        let row = &pos[0];
        assert_eq!(row[0], [0, 0, 0]);
        assert_eq!(row[1], [0, 0, 0]);
        // image llm 1x1 at start 1
        assert_eq!(row[2], [1, 1, 1]);
        assert_eq!(row[3], [2, 2, 2]);
        assert_eq!(row[4], [0, 0, 0]);
        assert_eq!(row[5], [0, 0, 0]);
        // delta over valid length 3: max 2 + 1 - 3 = 0
        assert_eq!(deltas, vec![0]);
    }

    #[test]
    fn test_rope_index_batched_grid_consumption() {
        let ids = vec![vec![0i64; 3], vec![0i64; 6]];
        let types = vec![vec![0u8, 1, 0], vec![0u8, 1, 1, 1, 1, 0]];
        let grids = [[1usize, 2, 2], [1, 4, 4]];
        let (pos, deltas) = rope_index(&ids, &types, &grids, &[], None, 2);
        // batch 0 consumes grid 0 (llm 1x1), batch 1 consumes grid 1 (llm 2x2)
        assert_eq!(pos[0][1], [1, 1, 1]);
        assert_eq!(pos[1][1], [1, 1, 1]);
        assert_eq!(pos[1][4], [1, 2, 2]);
        assert_eq!(deltas.len(), 2);
    }

    #[test]
    fn test_vision_position_ids_time_interval_quantization() {
        // t coords quantized by time_interval BEFORE start offset (py L1359/L1365)
        let ids = vision_position_ids(10, [3, 2, 2], 1, 1, 1.5);
        // arange(3)*1.5 = [0, 1.5, 3.0] -> long [0, 1, 3] -> +10 = [10, 11, 13]
        assert_eq!(ids[0][0], 10);
        assert_eq!(ids[4][0], 11);
        assert_eq!(ids[8][0], 13);
        assert_eq!(ids[0], [10, 10, 10]);
        assert_eq!(ids[3], [10, 11, 11]);
    }

    #[test]
    fn test_decode_position_ids_extrapolation() {
        let got = decode_position_ids(10, 3, -5);
        assert_eq!(got, vec![[5, 5, 5], [6, 6, 6], [7, 7, 7]]);
        let got = decode_position_ids(0, 2, 0);
        assert_eq!(got, vec![[0, 0, 0], [1, 1, 1]]);
    }

    #[test]
    fn test_mrope_section_parse_from_parameters() {
        let rope = MropeEmbedding::new(16, 8, 4, 10000.0, None, Some(section_params([2, 1, 1])));
        assert_eq!(rope.mrope_section, [2, 1, 1]);
    }

    #[test]
    #[should_panic(expected = "must sum to rotary_dim/2")]
    fn test_section_sum_mismatch_panics() {
        MropeEmbedding::new(16, 8, 4, 10000.0, None, Some(section_params([2, 2, 1])));
    }
}
