//! Per-request axial 2D RoPE table for the Qwen3.5 vision encoder
//! (modeling_qwen3_5.py L1178, `position_embeddings = self.rotary_pos_emb(...)`).
//!
//! Request-level table producer: no operator, no graph node. The shared
//! `rope::AxialRotaryEmbedding` precomputes the coordinate axis table at
//! construction (no trig on the request path); `update_plan` gathers one
//! interleaved (cos, sin) row per patch into the preallocated table tensor.
//! VisionBlock attention consumes the table via `apply_rotary_pos_emb_vision`
//! (fp32 intermediate, in-place per q/k head).

use std::ops::{AddAssign, Neg, Sub};

use super::plan::VisionPlan;
use crate::config::VisionConfig;
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::num_traits::{FromNumber, NegInfinity};
use crate::tensor::{GlobalOperatorQueue, Tensor};
use crate::transformer::rope::AxialRotaryEmbedding;

pub struct VisionRotary<T>
where
    T: Copy + PartialOrd,
{
    axial: AxialRotaryEmbedding,
    /// `[max_patches, head_dim]` interleaved (cos, sin) rows in merge-block
    /// order; refilled per request, read-only during replay.
    table: Tensor<T>,
}

impl<T> VisionRotary<T>
where
    T: Copy
        + PartialOrd
        + Default
        + Sub<Output = T>
        + Neg<Output = T>
        + NegInfinity
        + AddAssign
        + FromNumber
        + GlobalMemPool
        + GlobalOperatorQueue,
{
    /// `max_grid` must cover the full-resolution max(h, w) of any request grid
    /// (the axial table capacity is full-resolution, not merge-granularity).
    pub fn new(config: &VisionConfig, max_patches: usize, max_grid: usize, scope: &str) -> Self {
        assert!(max_patches > 0 && max_grid > 0);
        let head_dim = config.hidden_size / config.num_heads;
        let axial = AxialRotaryEmbedding::new(head_dim, max_grid, config.rope_parameters.clone());
        // No .weight/.bias suffix: the table is activation-like, allocated
        // zeroed by the generic visual pool pattern.
        let table = Tensor::zeros(
            vec![max_patches, head_dim],
            format!("{scope}.rotary_pos_emb.table"),
        );
        Self { axial, table }
    }

    /// Gather the per-patch rope rows for this request (outside the graph; the
    /// gather Vec lives at request level, same as VisionPlan itself). Frames of
    /// one grid share identical coordinates, so only the first frame is
    /// gathered; the remaining t-1 frames are tiled copies.
    pub fn update_plan(&mut self, plan: &VisionPlan) {
        let rows = plan.total_patches;
        let max_patches = self.table.shape[0];
        assert!(
            rows <= max_patches,
            "plan has {rows} patch rows but capacity is {max_patches}"
        );
        assert!(
            plan.position_ids
                .iter()
                .all(|&[h, w]| h < self.axial.max_grid && w < self.axial.max_grid),
            "grid coordinates exceed max_grid {}",
            self.axial.max_grid
        );
        debug_assert_eq!(plan.position_ids.len(), rows);

        let head_dim = self.axial.head_dim;
        let mut row_base = 0usize;
        for &[t, gh, gw] in &plan.grid_thw {
            let frame_rows = gh * gw;
            // First frame: pure gather from the construction-time axis table.
            let gathered = self
                .axial
                .forward::<T>(&plan.position_ids[row_base..row_base + frame_rows]);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    gathered.as_ptr(),
                    self.table.data.add(row_base * head_dim),
                    gathered.len(),
                );
                // Remaining frames: bit-identical tile of the first frame.
                let frame_elems = frame_rows * head_dim;
                let table = std::slice::from_raw_parts_mut(self.table.data, rows * head_dim);
                for f in 1..t {
                    table.copy_within(
                        row_base * head_dim..row_base * head_dim + frame_elems,
                        (row_base + f * frame_rows) * head_dim,
                    );
                }
            }
            row_base += t * frame_rows;
        }
        debug_assert_eq!(row_base, rows);
    }

    /// The per-request rope table, consumed by VisionBlock attention.
    pub fn table(&self) -> &Tensor<T> {
        &self.table
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::modality::vision::plan::plan_batch;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use std::collections::HashMap;
    use std::f16;

    /// f32 table rows match an independent manual angle computation: row 0 is
    /// coordinate (0,0) (identity cos/sin), row 2 is (1,0) (H block rotates by
    /// inv_freq, W block stays identity). Also checks the copy really landed in
    /// the pool tensor and capacity rows beyond the plan stay zero.
    #[test]
    fn test_update_plan_table_golden() {
        f32::init_global(HashMap::new());
        let config = VisionConfig::default();
        let head_dim = config.hidden_size / config.num_heads; // 72
        let max_patches = 20;
        let plan = plan_batch(&[[1, 4, 4]], &config); // 16 rows
        let mut rotary = VisionRotary::<f32>::new(&config, max_patches, 8, VISUAL_SCOPE);
        rotary.update_plan(&plan);

        // merge-block order: first group coords (0,0),(0,1),(1,0),(1,1)
        assert_eq!(&plan.position_ids[..4], &[[0, 0], [0, 1], [1, 0], [1, 1]]);

        let pairs = head_dim / 4; // 18 frequencies per axis
        let half = head_dim / 2;
        unsafe {
            let got = std::slice::from_raw_parts(rotary.table().data, max_patches * head_dim);
            // row 0 = (0,0): identity
            for j in 0..pairs {
                assert!((got[2 * j] - 1.0).abs() < 1e-6);
                assert!(got[2 * j + 1].abs() < 1e-6);
            }
            // row 2 = (1,0): H block angle = inv_freq[j], W block identity
            let row = &got[2 * head_dim..3 * head_dim];
            for j in 0..pairs {
                let inv = 10000.0f32.powf((2 * j) as f32 / half as f32).recip();
                assert!((row[2 * j] - inv.cos()).abs() < 1e-6);
                assert!((row[2 * j + 1] - inv.sin()).abs() < 1e-6);
                assert!((row[half + 2 * j] - 1.0).abs() < 1e-6);
                assert!(row[half + 2 * j + 1].abs() < 1e-6);
            }
            // rows beyond the plan stay zero (never consumed downstream)
            for v in &got[plan.total_patches * head_dim..] {
                assert_eq!(*v, 0.0);
            }
        }
    }

    /// f16 instantiation gathers the same angles within f16 rounding.
    #[test]
    fn test_update_plan_f16_matches_f32_angles() {
        f16::init_global(HashMap::new());
        let config = VisionConfig::default();
        let head_dim = config.hidden_size / config.num_heads;
        let plan = plan_batch(&[[1, 4, 4]], &config);
        let mut rotary = VisionRotary::<f16>::new(&config, 16, 8, VISUAL_SCOPE);
        rotary.update_plan(&plan);

        let expect =
            AxialRotaryEmbedding::new(head_dim, 8, None).forward::<f32>(&plan.position_ids);
        unsafe {
            let got = std::slice::from_raw_parts(rotary.table().data, 16 * head_dim);
            for (g, e) in got.iter().zip(expect.iter()) {
                assert!((f32::from(*g) - e).abs() < 1e-3);
            }
        }
    }

    /// Frame tiling: a t=3 video plan gathers only the first frame and copies
    /// the rest; the table must stay bit-identical to a full-position gather.
    #[test]
    fn test_update_plan_video_tiling_matches_full_gather() {
        f32::init_global(HashMap::new());
        let config = VisionConfig::default();
        let head_dim = config.hidden_size / config.num_heads;
        let plan = plan_batch(&[[3, 4, 4]], &config); // 48 rows, 3 identical frames
        let mut rotary = VisionRotary::<f32>::new(&config, 48, 8, VISUAL_SCOPE);
        rotary.update_plan(&plan);

        let expect =
            AxialRotaryEmbedding::new(head_dim, 8, None).forward::<f32>(&plan.position_ids);
        unsafe {
            let got = std::slice::from_raw_parts(rotary.table().data, 48 * head_dim);
            // Same gather source and order: exact equality, frame copies included.
            assert_eq!(got, &expect[..]);
        }
    }

    #[test]
    #[should_panic(expected = "capacity")]
    fn test_update_plan_over_capacity_panics() {
        f32::init_global(HashMap::new());
        let config = VisionConfig::default();
        let plan = plan_batch(&[[1, 4, 4]], &config); // 16 rows
        let mut rotary = VisionRotary::<f32>::new(&config, 8, 8, VISUAL_SCOPE);
        rotary.update_plan(&plan);
    }

    #[test]
    #[should_panic(expected = "max_grid")]
    fn test_update_plan_coordinate_out_of_bounds_panics() {
        f32::init_global(HashMap::new());
        let config = VisionConfig::default();
        let plan = plan_batch(&[[1, 4, 4]], &config); // coords up to 3
        let mut rotary = VisionRotary::<f32>::new(&config, 16, 2, VISUAL_SCOPE);
        rotary.update_plan(&plan);
    }
}
