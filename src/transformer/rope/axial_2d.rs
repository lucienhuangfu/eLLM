//! Axial 2D RoPE for the Qwen3.5 vision encoder (modeling_qwen3_5.py L75-L136).
//!
//! H and W grids share one inv_freq set (`head_dim/4` frequencies per axis); the final
//! angles rotate over the whole head dim, no partial rotation. The HF cos/sin layout
//! `[h18, w18, h18, w18]` with rotate_half is element-wise identical to the shared
//! interleaved-pair table gathered here (first half pairs = H, second half = W).
//!
//! Thin variant over the shared axis core: only the pair->axis block map and the
//! full-resolution grid coordinate planning (merge-block order) live here.

use std::collections::HashMap;

use super::axis;
use crate::num_traits::FromNumber;
use serde_json::Value;

/// In-place vision rotate-half apply (fp32 intermediate, zero allocation), shared core.
/// Mirrors modeling_qwen3_5.py apply_rotary_pos_emb_vision (L987-L998); call per q/k head.
pub use super::axis::apply_rotate_half as apply_rotary_pos_emb_vision;

#[derive(Debug, Clone)]
pub struct AxialRotaryEmbedding {
    pub head_dim: usize,
    pub max_grid: usize,
    axis_table: Vec<f32>,
    pair_axis: Vec<u8>,
}

impl AxialRotaryEmbedding {
    /// `rope_parameters`: rope_type defaults to "axial" (any other value panics, py L88-L89),
    /// rope_theta defaults to 10000.0. `max_grid` bounds the full-resolution coordinates.
    pub fn new(
        head_dim: usize,
        max_grid: usize,
        rope_parameters: Option<HashMap<String, Value>>,
    ) -> Self {
        debug_assert!(
            head_dim % 4 == 0,
            "axial rope needs head_dim divisible by 4"
        );
        let params = rope_parameters.unwrap_or_default();
        let rope_type = params
            .get("rope_type")
            .and_then(|v| v.as_str())
            .unwrap_or("axial");
        assert!(
            rope_type == "axial",
            "AxialRotaryEmbedding supports only axial rope, but requested {rope_type}"
        );
        let theta = params
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;

        // spatial_dim = head_dim/2; one_d inv_freqs(spatial_dim) yields head_dim/4 freqs,
        // exactly the axial formula 1/(theta^(arange(0, spatial_dim, 2)/spatial_dim)).
        let dim = head_dim / 2;
        let axis_table = axis::build_axis_table(dim, max_grid, theta, None);

        // Block map: first head_dim/4 pairs read the H axis (1), rest read W (2).
        let pairs = head_dim / 4;
        let mut pair_axis = vec![1u8; pairs];
        pair_axis.extend(std::iter::repeat(2u8).take(pairs));

        Self {
            head_dim,
            max_grid,
            axis_table,
            pair_axis,
        }
    }

    /// Build the per-patch rope table `[N, head_dim]` (interleaved cos/sin pairs).
    /// `position_ids` rows are (h, w) full-resolution coordinates in merge-block order; pure gather, no trig.
    pub fn forward<T: FromNumber>(&self, position_ids: &[[usize; 2]]) -> Vec<T> {
        let positions: Vec<[usize; 3]> = position_ids.iter().map(|&[h, w]| [0, h, w]).collect();
        axis::gather_table(
            &self.axis_table,
            self.head_dim / 2,
            self.head_dim,
            &self.pair_axis,
            &positions,
        )
    }
}

/// Full-resolution (h, w) patch coordinates for every patch row, laid out in
/// spatial-merge-block order matching the feature module row order
/// `grid_t -> gh/m -> gw/m -> mh -> mw`: within each m*m merge group the rows are
/// `(br*m+ir, bc*m+ic)` for `ir, ic in 0..m`.
///
/// Verified against upstream vision_utils.get_vision_position_ids (source fetched
/// 2026-12-02): meshgrid arange(h)/arange(w) reshaped to (h/m, m, w/m, m) and
/// transposed to block-major order, repeated along t. The axial table capacity must
/// therefore cover the full-resolution max(h, w), not max(h/m, w/m).
pub fn grid_position_ids(grid_thw: &[[usize; 3]], merge_size: usize) -> Vec<[usize; 2]> {
    debug_assert!(merge_size > 0);
    let mut out = Vec::new();
    for &[t, gh, gw] in grid_thw {
        debug_assert!(gh % merge_size == 0 && gw % merge_size == 0);
        let (block_h, block_w) = (gh / merge_size, gw / merge_size);
        for _ in 0..t {
            for br in 0..block_h {
                for bc in 0..block_w {
                    for ir in 0..merge_size {
                        for ic in 0..merge_size {
                            out.push([br * merge_size + ir, bc * merge_size + ic]);
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod test {
    use super::*;
    use serde_json::json;

    /// Naive py-style reference: freqs (2, N, pairs) -> cos/sin -> recomposition
    /// [h, w, h, w] -> rotate_half apply in fp32 (modeling_qwen3_5.py L116-L136, L987-L998).
    fn py_reference(head_dim: usize, theta: f32, coords: &[[usize; 2]], q: &[f32]) -> Vec<f32> {
        let spatial_dim = head_dim / 2;
        let pairs = head_dim / 4;
        let inv: Vec<f32> = (0..pairs)
            .map(|j| theta.powf((2 * j) as f32 / spatial_dim as f32).recip())
            .collect();
        let half = head_dim / 2;
        let mut out = Vec::with_capacity(coords.len() * head_dim);
        for (n, &[h, w]) in coords.iter().enumerate() {
            // recomposition: [h(pairs), w(pairs), h(pairs), w(pairs)]
            let mut cos = vec![0.0f32; head_dim];
            let mut sin = vec![0.0f32; head_dim];
            for j in 0..pairs {
                let ah = h as f32 * inv[j];
                let aw = w as f32 * inv[j];
                for &off in &[0, half] {
                    cos[off + j] = ah.cos();
                    sin[off + j] = ah.sin();
                    cos[off + pairs + j] = aw.cos();
                    sin[off + pairs + j] = aw.sin();
                }
            }
            let x = &q[n * head_dim..(n + 1) * head_dim];
            for i in 0..half {
                out.push(x[i] * cos[i] - x[i + half] * sin[i]);
            }
            for i in 0..half {
                out.push(x[i + half] * cos[i + half] + x[i] * sin[i + half]);
            }
        }
        out
    }

    #[test]
    fn test_forward_matches_py_reference_equivalence_gate() {
        let head_dim = 72;
        let coords = [[0usize, 0], [1, 0], [0, 1], [3, 7], [42, 63], [5, 5]];
        let q: Vec<f32> = (0..coords.len() * head_dim)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let rope = AxialRotaryEmbedding::new(head_dim, 64, None);
        let table = rope.forward::<f32>(&coords);
        let mut got = q.clone();
        for (n, row) in table.chunks(head_dim).enumerate() {
            apply_rotary_pos_emb_vision(&mut got[n * head_dim..(n + 1) * head_dim], row);
        }
        let expect = py_reference(head_dim, 10000.0, &coords, &q);
        for (g, e) in got.iter().zip(expect.iter()) {
            assert!((g - e).abs() < 1e-5, "got {g}, expect {e}");
        }
    }

    #[test]
    fn test_zero_coordinate_is_identity() {
        let rope = AxialRotaryEmbedding::new(72, 8, None);
        let table = rope.forward::<f32>(&[[0, 0]]);
        for j in 0..36 {
            assert!((table[2 * j] - 1.0).abs() < 1e-6);
            assert!(table[2 * j + 1].abs() < 1e-6);
        }
    }

    #[test]
    fn test_hw_block_layout_and_swap_symmetry() {
        let rope = AxialRotaryEmbedding::new(72, 64, None);
        let hw = rope.forward::<f32>(&[[3, 7]]);
        let wh = rope.forward::<f32>(&[[7, 3]]);
        // first 36 elements (18 pairs) = H block, last 36 = W block
        assert_eq!(&hw[..36], &wh[36..]);
        assert_eq!(&hw[36..], &wh[..36]);
        // H block must differ from W block for h != w
        assert_ne!(&hw[..36], &hw[36..]);
    }

    #[test]
    fn test_theta_from_rope_parameters() {
        let mut params = HashMap::new();
        params.insert("rope_type".to_string(), json!("axial"));
        params.insert("rope_theta".to_string(), json!(500000.0));
        let rope = AxialRotaryEmbedding::new(72, 8, Some(params));
        let table = rope.forward::<f32>(&[[1, 0]]);
        let inv0 = 500000.0f32.powf(0.0).recip();
        assert!((table[0] - inv0.cos()).abs() < 1e-6);
        let inv1 = 500000.0f32.powf(2.0 / 36.0).recip();
        assert!((table[2] - inv1.cos()).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "supports only axial rope")]
    fn test_non_axial_panics() {
        let mut params = HashMap::new();
        params.insert("rope_type".to_string(), json!("yarn"));
        AxialRotaryEmbedding::new(72, 8, Some(params));
    }

    #[test]
    fn test_grid_position_ids_golden_blog_sample() {
        // blog golden sample: grid [1, 86, 128], merge 2 -> 11008 patches
        let coords = grid_position_ids(&[[1, 86, 128]], 2);
        assert_eq!(coords.len(), 11008);
        // full-resolution bounds: 86 x 128 patches
        assert!(coords.iter().all(|&[h, w]| h < 86 && w < 128));
        // first merge group: full-resolution rows (0,0),(0,1),(1,0),(1,1)
        assert_eq!(&coords[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);
        // row order t -> bh -> bw -> mh -> mw: rows 4..8 = second block column
        assert_eq!(&coords[4..8], &[[0, 2], [0, 3], [1, 2], [1, 3]]);
        // second block row starts at 64*4 = 256
        assert_eq!(&coords[256..260], &[[2, 0], [2, 1], [3, 0], [3, 1]]);
        // last group = bottom-right merge block
        assert_eq!(
            &coords[11004..],
            &[[84, 126], [84, 127], [85, 126], [85, 127]]
        );
    }

    #[test]
    fn test_grid_position_ids_multi_frame() {
        let coords = grid_position_ids(&[[2, 4, 4]], 2);
        assert_eq!(coords.len(), 2 * 2 * 2 * 4);
        // frame 2 repeats the same block coordinates
        assert_eq!(&coords[..16], &coords[16..]);
    }
}
