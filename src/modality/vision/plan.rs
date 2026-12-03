//! Request-level static planning for the Qwen3.5 vision encoder.
//!
//! Everything here is derived from `grid_thw` alone, outside the static graph
//! (mirrors `feature::kernel::plan_batch`, which plans the pixel row layout;
//! this module plans the encoder tables consumed on top of those rows):
//!
//! - learned pos_embed bilinear interpolation indices/weights
//!   (upstream vision_utils.get_vision_interpolation_indices_and_weights,
//!   bilinear / align_corners=True / border padding — the combination hardcoded
//!   by modeling_qwen3_5.py L1164-L1171);
//! - axial 2D RoPE coordinates (delegates to `rope::grid_position_ids`);
//! - per-frame attention segment boundaries `cu_seqlens`
//!   (upstream vision_utils.get_vision_cu_seqlens, merge_temporal=False).
//!
//! Interpolation runs on the FULL (h, w) patch grid; `spatial_merge_size` only
//! selects the merge-block output row order, which matches the feature module
//! row order `grid_t -> gh/m -> gw/m -> mh -> mw` row for row.

use crate::config::VisionConfig;
use crate::transformer::rope::grid_position_ids;

/// Batch-level vision encoder plan: one flat table set covering every patch row
/// of every image/video in the request, in feature row order.
#[derive(Debug, Clone)]
pub struct VisionPlan {
    /// Per patch row: 4 gather indices into the flattened `(side, side)` pos_embed
    /// table, tap order (h0w0, h0w1, h1w0, h1w1).
    pub interp_indices: Vec<[usize; 4]>,
    /// Per patch row: the 4 bilinear weights (outer product of the per-axis hat
    /// kernels); each row sums to 1.
    pub interp_weights: Vec<[f32; 4]>,
    /// Full-resolution (h, w) coordinates in merge-block order, for axial 2D RoPE.
    pub position_ids: Vec<[usize; 2]>,
    /// Cumulative attention segment boundaries, `num_segments + 1` entries,
    /// leading 0; one `h * w` segment per frame.
    pub cu_seqlens: Vec<usize>,
    /// Largest segment length (`max(h * w)`).
    pub max_seqlen: usize,
    /// Total patch rows across the batch (`sum(t * h * w)`).
    pub total_patches: usize,
    /// The request grids this plan was derived from, in batch order. Lets
    /// consumers tile per-frame tables (frames of one grid are identical)
    /// and derive per-image LLM token counts (`grid.prod() / merge²`).
    pub grid_thw: Vec<[usize; 3]>,
}

/// Plan the encoder tables for a whole batch of grids. Pure request-level data;
/// tensor-ification happens when the ViT graph is assembled.
pub fn plan_batch(grid_thw: &[[usize; 3]], config: &VisionConfig) -> VisionPlan {
    let merge = config.spatial_merge_size;
    assert!(merge > 0, "spatial_merge_size must be > 0");
    let side = config.num_position_embeddings.isqrt();
    assert!(
        side * side == config.num_position_embeddings,
        "num_position_embeddings must be a perfect square (side x side table)"
    );

    let total_patches: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
    let mut interp_indices = Vec::with_capacity(total_patches);
    let mut interp_weights = Vec::with_capacity(total_patches);
    let mut cu_seqlens = vec![0usize];
    let mut max_seqlen = 0usize;

    for &[t, gh, gw] in grid_thw {
        assert!(
            gh % merge == 0 && gw % merge == 0,
            "grid h/w must be divisible by spatial_merge_size"
        );
        let (block_h, block_w) = (gh / merge, gw / merge);
        // Frames of one grid share identical per-frame tables: compute the
        // first frame once, then tile it t-1 times (pure copy, no recompute).
        let frame_start = interp_indices.len();
        // Merge-block row order, identical to the feature pixel row order.
        for br in 0..block_h {
            for bc in 0..block_w {
                for ir in 0..merge {
                    for ic in 0..merge {
                        let row = br * merge + ir;
                        let col = bc * merge + ic;
                        let (h_taps, h_weights) = interpolation_axis_taps(row, gh, side);
                        let (w_taps, w_weights) = interpolation_axis_taps(col, gw, side);
                        // 2D separable outer product, h outer / w inner.
                        let mut indices = [0usize; 4];
                        let mut weights = [0f32; 4];
                        for a in 0..2 {
                            for b in 0..2 {
                                indices[a * 2 + b] = h_taps[a] * side + w_taps[b];
                                weights[a * 2 + b] = h_weights[a] * w_weights[b];
                            }
                        }
                        interp_indices.push(indices);
                        interp_weights.push(weights);
                    }
                }
            }
        }
        let frame_end = interp_indices.len();
        for _ in 1..t {
            interp_indices.extend_from_within(frame_start..frame_end);
            interp_weights.extend_from_within(frame_start..frame_end);
        }
        let segment = gh * gw;
        for _ in 0..t {
            cu_seqlens.push(cu_seqlens.last().unwrap() + segment);
            max_seqlen = max_seqlen.max(segment);
        }
    }

    let position_ids = grid_position_ids(grid_thw, merge);
    debug_assert_eq!(position_ids.len(), total_patches);

    VisionPlan {
        interp_indices,
        interp_weights,
        position_ids,
        cu_seqlens,
        max_seqlen,
        total_patches,
        grid_thw: grid_thw.to_vec(),
    }
}

/// Per-axis bilinear taps into a `side`-length source table for target position
/// `coord` on an axis of length `size`. Mirrors upstream
/// `_interpolation_axis_taps_weights` with mode="bilinear", align_corners=True,
/// padding="border": closed form of `linspace(0, side-1, size)[coord]`, taps
/// clamped to the border, linear hat weights. `size == 1` is guarded against
/// divide-by-zero (coord is 0, so src is 0 too).
fn interpolation_axis_taps(coord: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = coord as f32 * (side - 1) as f32 / (size - 1).max(1) as f32;
    let floor = src.floor();
    let f = floor as isize;
    let last = side as isize - 1;
    let taps = [f.clamp(0, last) as usize, (f + 1).clamp(0, last) as usize];
    let distance = src - floor;
    let weights = [(1.0 - distance).max(0.0), distance.max(0.0)];
    (taps, weights)
}

#[cfg(test)]
mod test {
    use super::*;

    fn config(side: usize, merge: usize) -> VisionConfig {
        VisionConfig {
            num_position_embeddings: side * side,
            spatial_merge_size: merge,
            ..Default::default()
        }
    }

    /// Upstream within-frame integer decode (vision_utils merge-block order).
    fn upstream_decode(within: usize, _h: usize, w: usize, m: usize) -> [usize; 2] {
        let blocks_w = w / m;
        let in_col = within % m;
        let in_row = (within / m) % m;
        let block_col = (within / (m * m)) % blocks_w;
        let block_row = within / (m * m * blocks_w);
        [block_row * m + in_row, block_col * m + in_col]
    }

    #[test]
    fn test_identity_grid_gathers_exact_table_rows() {
        // side == h == w: src lands on integers, weight 1 on the exact table row.
        let plan = plan_batch(&[[1, 4, 4]], &config(4, 2));
        assert_eq!(plan.total_patches, 16);
        for (n, &[h, w]) in plan.position_ids.iter().enumerate() {
            assert_eq!(plan.interp_indices[n][0], h * 4 + w);
            assert_eq!(plan.interp_weights[n], [1.0, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn test_endpoint_mapping_and_weight_sums() {
        let plan = plan_batch(&[[1, 86, 128]], &config(48, 2));
        assert_eq!(plan.total_patches, 11008);
        // row 0 / col 0 -> src 0 -> table index 0 with weight 1.
        assert_eq!(plan.interp_indices[0][0], 0);
        assert_eq!(plan.interp_weights[0], [1.0, 0.0, 0.0, 0.0]);
        // last patch (85, 127) -> src (47, 47) -> table index 48*48-1.
        let last = plan.total_patches - 1;
        assert_eq!(plan.position_ids[last], [85, 127]);
        assert_eq!(plan.interp_indices[last][0], 48 * 48 - 1);
        assert_eq!(plan.interp_weights[last], [1.0, 0.0, 0.0, 0.0]);
        for w in &plan.interp_weights {
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "weights must sum to 1, got {sum}");
        }
    }

    #[test]
    fn test_size_one_axis_no_divide_by_zero() {
        // h == 1 with merge 1: clamp(size-1, min=1) guard, src = 0.
        let plan = plan_batch(&[[1, 1, 4]], &config(48, 1));
        assert_eq!(plan.total_patches, 4);
        for n in 0..4 {
            assert_eq!(plan.position_ids[n][0], 0);
            // h axis: src = 0, taps [0, 1] (second tap clamped to the table
            // border, hat weight 0), so the h1 indices are offset by one table row.
            assert_eq!(plan.interp_indices[n][2], plan.interp_indices[n][0] + 48);
            assert_eq!(plan.interp_indices[n][3], plan.interp_indices[n][1] + 48);
            // h weight 1 on tap 0, h weight 0 on tap 1.
            assert!((plan.interp_weights[n][0] + plan.interp_weights[n][1] - 1.0).abs() < 1e-6);
            assert!(plan.interp_weights[n][2].abs() < 1e-6);
            assert!(plan.interp_weights[n][3].abs() < 1e-6);
        }
        // col 0 on w size 4 -> exact table index 0 with weight 1.
        assert_eq!(plan.interp_indices[0][0], 0);
        assert_eq!(plan.interp_weights[0], [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_hand_computed_golden_taps() {
        // side=48, h=86, row 43: src = 43*47/85 = 23.776470588...
        let (taps, weights) = interpolation_axis_taps(43, 86, 48);
        assert_eq!(taps, [23, 24]);
        let d = 43.0f32 * 47.0 / 85.0 - 23.0;
        assert!((weights[0] - (1.0 - d)).abs() < 1e-6);
        assert!((weights[1] - d).abs() < 1e-6);

        // Integration: grid [1, 86, 48], patch (row 43, col 0) sits at
        // br=21, bc=0, ir=1, ic=0 -> within-frame row 21*24*4 + 2 = 2018.
        let plan = plan_batch(&[[1, 86, 48]], &config(48, 2));
        let n = 2018;
        assert_eq!(plan.position_ids[n], [43, 0]);
        // w axis: col 0 on size 48 -> tap 0 weight 1, tap 1 weight 0.
        assert_eq!(
            plan.interp_indices[n],
            [23 * 48, 23 * 48 + 1, 24 * 48, 24 * 48 + 1]
        );
        assert!((plan.interp_weights[n][0] - (1.0 - d)).abs() < 1e-6);
        assert!(plan.interp_weights[n][1].abs() < 1e-6);
        assert!((plan.interp_weights[n][2] - d).abs() < 1e-6);
        assert!(plan.interp_weights[n][3].abs() < 1e-6);
    }

    #[test]
    fn test_merge_block_row_order() {
        let plan = plan_batch(&[[1, 4, 4]], &config(48, 2));
        assert_eq!(&plan.position_ids[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);
        assert_eq!(&plan.position_ids[4..8], &[[0, 2], [0, 3], [1, 2], [1, 3]]);
        assert_eq!(&plan.position_ids[8..12], &[[2, 0], [2, 1], [3, 0], [3, 1]]);
    }

    #[test]
    fn test_multi_frame_and_multi_image_cu_seqlens() {
        let plan = plan_batch(&[[1, 4, 4], [2, 2, 2]], &config(48, 2));
        assert_eq!(plan.total_patches, 24);
        assert_eq!(plan.cu_seqlens, vec![0, 16, 20, 24]);
        assert_eq!(plan.max_seqlen, 16);
        // video frames repeat the same per-frame tables.
        assert_eq!(plan.interp_indices[16..20], plan.interp_indices[20..24]);
        assert_eq!(plan.position_ids[16..20], plan.position_ids[20..24]);
    }

    #[test]
    fn test_video_frame_dedup_matches_per_frame_recompute() {
        // t=3 video: tiled frames must be bit-identical to a per-frame
        // recompute (single-frame plan_batch), and grid_thw round-trips.
        let grids = [[3usize, 6, 8], [1, 4, 4], [2, 8, 6]];
        let cfg = config(48, 2);
        let plan = plan_batch(&grids, &cfg);
        assert_eq!(plan.grid_thw, grids);
        let mut n = 0usize;
        for &[t, h, w] in &grids {
            let single = plan_batch(&[[1, h, w]], &cfg);
            let frame_rows = h * w;
            for f in 0..t {
                let base = n + f * frame_rows;
                assert_eq!(
                    &plan.interp_indices[base..base + frame_rows],
                    &single.interp_indices[..frame_rows]
                );
                assert_eq!(
                    &plan.interp_weights[base..base + frame_rows],
                    &single.interp_weights[..frame_rows]
                );
                assert_eq!(
                    &plan.position_ids[base..base + frame_rows],
                    &single.position_ids[..frame_rows]
                );
            }
            n += t * frame_rows;
        }
        assert_eq!(n, plan.total_patches);
    }

    #[test]
    fn test_matches_upstream_within_decode() {
        let grids = [[3usize, 6, 8], [1, 4, 4], [2, 8, 6]];
        let m = 2;
        let plan = plan_batch(&grids, &config(48, m));
        let mut n = 0usize;
        for &[t, h, w] in &grids {
            for _ in 0..t {
                for within in 0..h * w {
                    assert_eq!(
                        plan.position_ids[n],
                        upstream_decode(within, h, w, m),
                        "row {n} within {within} of grid {h}x{w}"
                    );
                    n += 1;
                }
            }
        }
        assert_eq!(n, plan.total_patches);
    }
}
