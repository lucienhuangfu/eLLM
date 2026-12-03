//! Qwen3.5 vision PatchEmbed (modeling_qwen3_5.py L951-L968).
//!
//! The HF module is a Conv3d with kernel == stride == (temporal_patch_size,
//! patch_size, patch_size). The feature module already flattens each patch to a
//! `[C, T, Ph, Pw]` row, so the convolution degenerates to a per-row GEMM
//! `[N, patch_dim] x [patch_dim, hidden_size] + bias` — exactly `MatMulAdd` with
//! the bias pre-broadcast into the residual buffer at construction time. No new
//! operator is needed.
//!
//! The checkpoint Conv3d weight `[hidden, C, T, Ph, Pw]` flattened row-major IS
//! the `[hidden, patch_dim]` B_nt layout (feature row order matches element for
//! element), so weight binding is a zero-copy shape view.
//!
//! The learned pos_embed addition (modeling_qwen3_5.py L1176-L1177,
//! `hidden += (pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)`)
//! is fused into the same residual buffer at request-planning time:
//! `update_plan` refills each active row with `bias + interpolated pos_embeds`
//! (fp32 accumulation), so the single GEMM emits patch projection + bias +
//! position embedding with no extra operator and no extra replay-time pass.

use std::ops::{AddAssign, Neg, Sub};

use super::plan::VisionPlan;
use crate::config::VisionConfig;
use crate::kernel::common::matmul_params::MatMulParams;
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::num_traits::{Exp, FromNumber, NegInfinity, Sigmoid, Sqrt};
use crate::tensor::{GlobalOperatorQueue, Tensor};

/// Same proven macro/micro tiling as DenseMlp: patch_dim 1536 % 64 == 0 and
/// hidden_size 1152 % 128 == 0 hold for the Qwen3.5 vision defaults.
const PATCH_EMBED_PARAMS: MatMulParams = MatMulParams {
    a_row_step_macro: 3,
    b_row_step_macro: 128,
    column_step_macro: 64,
    a_row_step_micro: 3,
    b_row_step_micro: 32,
};

pub struct PatchEmbed<T>
where
    T: Copy + PartialOrd,
{
    proj_weight: Tensor<T>,
    /// Learned position table `[num_position_embeddings, hidden_size]`, bound
    /// from the checkpoint key `model.visual.pos_embed.weight` (HF nn.Embedding).
    pos_table: Tensor<T>,
    /// Single-row conv bias view, kept for the per-request residual refill.
    bias: Tensor<T>,
    /// `[max_patches, hidden_size]` residual: every row starts as bias (tiled
    /// once at construction); `update_plan` refills the active rows with
    /// `bias + pos_embeds` per request. Read-only during replay.
    bias_broadcast: Tensor<T>,
    scope_name: String,
}

impl<T> PatchEmbed<T>
where
    T: Copy
        + PartialOrd
        + Default
        + Sub<Output = T>
        + Neg<Output = T>
        + Exp
        + NegInfinity
        + Sigmoid
        + Sqrt
        + AddAssign
        + FromNumber
        + Into<f32>
        + GlobalMemPool
        + GlobalOperatorQueue,
{
    /// `scope` is the visual tower scope (`tensor_name::VISUAL_SCOPE`); leaf
    /// names mirror the HF `model.visual.patch_embed.*` keys exactly so weight
    /// loading fills them. `max_patches` caps the per-request patch row count.
    pub fn new(config: &VisionConfig, max_patches: usize, scope: &str) -> Self {
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        assert!(hidden > 0 && patch_dim > 0 && max_patches > 0);

        let proj_weight = Tensor::zeros(
            vec![hidden, patch_dim],
            format!("{scope}.patch_embed.proj.weight"),
        );

        let pos_table = Tensor::zeros(
            vec![config.num_position_embeddings, hidden],
            format!("{scope}.pos_embed.weight"),
        );

        // Bind the loaded bias and tile it across all capacity rows as the
        // baseline; update_plan refills the active rows with bias + pos_embeds.
        let bias = Tensor::zeros(vec![hidden], format!("{scope}.patch_embed.proj.bias"));
        let bias_broadcast = Tensor::zeros(
            vec![max_patches, hidden],
            format!("{scope}.patch_embed.bias_broadcast"),
        );
        unsafe {
            let bias_row = std::slice::from_raw_parts(bias.data, hidden);
            let broadcast =
                std::slice::from_raw_parts_mut(bias_broadcast.data, max_patches * hidden);
            for row in broadcast.chunks_mut(hidden) {
                row.copy_from_slice(bias_row);
            }
        }

        Self {
            proj_weight,
            pos_table,
            bias,
            bias_broadcast,
            scope_name: scope.to_string(),
        }
    }

    /// Enqueue the patch projection GEMM + bias. `pixel_values` is the feature
    /// module output `[capacity_rows, patch_dim]`; the active row count is passed
    /// via the queue's `total_size` at replay time.
    pub fn forward(&self, pixel_values: &Tensor<T>, decode_only_flag: bool) -> Tensor<T> {
        debug_assert_eq!(pixel_values.last_dim(), self.proj_weight.shape[1]);
        pixel_values.matmul_add(
            &self.proj_weight,
            &self.bias_broadcast,
            PATCH_EMBED_PARAMS,
            decode_only_flag,
            format!("{}.patch_embed.output", self.scope_name),
        )
    }

    /// Refill the residual rows of the active patches with `bias + pos_embeds`
    /// (fp32 accumulation), absorbing HF's `hidden += pos_embeds` step into the
    /// GEMM residual. Request-level, outside the graph; rows beyond the plan
    /// keep the construction-time bias baseline (padded-row outputs are never
    /// consumed downstream). Frames of one grid carry identical rows, so only
    /// the first frame is recomputed; the remaining t-1 frames are tiled copies.
    pub fn update_plan(&mut self, plan: &VisionPlan) {
        let rows = plan.total_patches;
        let max_patches = self.bias_broadcast.shape[0];
        assert!(
            rows <= max_patches,
            "plan has {rows} patch rows but capacity is {max_patches}"
        );
        debug_assert_eq!(plan.interp_indices.len(), rows);
        debug_assert_eq!(plan.interp_weights.len(), rows);

        let hidden = self.bias.shape[0];
        unsafe {
            let bias = std::slice::from_raw_parts(self.bias.data, hidden);
            let table =
                std::slice::from_raw_parts(self.pos_table.data, self.pos_table.element_count());
            let residual = std::slice::from_raw_parts_mut(self.bias_broadcast.data, rows * hidden);
            let mut row_base = 0usize;
            for &[t, gh, gw] in &plan.grid_thw {
                let frame_rows = gh * gw;
                // First frame: fp32 bias + 4-tap interpolated pos_embed refill.
                for m in row_base..row_base + frame_rows {
                    let indices = plan.interp_indices[m];
                    let weights = plan.interp_weights[m];
                    for j in 0..hidden {
                        let mut acc: f32 = bias[j].into();
                        for k in 0..4 {
                            let tap: f32 = table[indices[k] * hidden + j].into();
                            acc += weights[k] * tap;
                        }
                        residual[m * hidden + j] = T::from_f32(acc);
                    }
                }
                // Remaining frames: bit-identical tile of the first frame.
                let frame_elems = frame_rows * hidden;
                for f in 1..t {
                    residual.copy_within(
                        row_base * hidden..row_base * hidden + frame_elems,
                        (row_base + f * frame_rows) * hidden,
                    );
                }
                row_base += t * frame_rows;
            }
            debug_assert_eq!(row_base, rows);
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::modality::vision::plan::plan_batch;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use std::collections::HashMap;
    use std::f16;

    /// Synthetic weights + 16 active patch rows (capacity 18, a micro-tile
    /// multiple), driven single-threaded through the operator queue; compared
    /// against a naive row-dot + bias reference.
    #[test]
    fn test_patch_embed_matches_naive_gemm_bias() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let max_patches = 18;
        let active = 16;

        let weight: Vec<f32> = (0..hidden * patch_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 2500.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            weight.clone(),
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        f32::init_global(parameters);
        f32::init_operator_queue();

        let input: Vec<f32> = (0..max_patches * patch_dim)
            .map(|i| {
                if i < active * patch_dim {
                    (((i * 17) % 97) as f32 - 48.0) / 100.0
                } else {
                    0.0
                }
            })
            .collect();
        let pixel_values = Tensor::from_vec(
            vec![max_patches, patch_dim],
            input.clone(),
            "model.feature.pixel_values.output".to_string(),
        );

        let embed = PatchEmbed::<f32>::new(&config, max_patches, VISUAL_SCOPE);
        let output = embed.forward(&pixel_values, false);
        assert_eq!(output.shape, vec![max_patches, hidden]);

        for op in f32::take_operator_queue() {
            op.run(0, 0, 0, active, 1, 0, &[], &mut vec![]);
        }

        unsafe {
            let out = std::slice::from_raw_parts(output.data, max_patches * hidden);
            for m in 0..active {
                for j in 0..hidden {
                    let mut acc = bias[j];
                    for k in 0..patch_dim {
                        acc += input[m * patch_dim + k] * weight[j * patch_dim + k];
                    }
                    let got = out[m * hidden + j];
                    assert!(
                        (got - acc).abs() <= 1e-3 * acc.abs().max(1.0),
                        "row {m} col {j}: got {got}, expect {acc}"
                    );
                }
            }
        }
    }

    /// The broadcast buffer really carries the bias on every capacity row, so
    /// runs with fewer active rows than capacity still read correct residuals.
    #[test]
    fn test_bias_broadcast_tiled_over_capacity() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let max_patches = 12;
        let bias: Vec<f32> = (0..hidden).map(|j| (j % 7) as f32 - 3.0).collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            vec![0.0f32; hidden * 1536],
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        f32::init_global(parameters);
        f32::init_operator_queue();

        let embed = PatchEmbed::<f32>::new(&config, max_patches, VISUAL_SCOPE);
        unsafe {
            let broadcast =
                std::slice::from_raw_parts(embed.bias_broadcast.data, max_patches * hidden);
            for row in broadcast.chunks(hidden) {
                assert_eq!(row, &bias[..]);
            }
        }
    }

    /// update_plan refills the active residual rows with bias + interpolated
    /// pos_embeds (fp32 golden reference); rows beyond the plan keep the bias
    /// baseline tiled at construction.
    #[test]
    fn test_update_plan_fills_residual_golden() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let num_pos = config.num_position_embeddings;
        let max_patches = 18;
        let plan = plan_batch(&[[1, 4, 4]], &config); // 16 patch rows

        let pos: Vec<f32> = (0..num_pos * hidden)
            .map(|i| (((i * 31) % 89) as f32 - 44.0) / 400.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            vec![0.0f32; hidden * 1536],
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        f32::init_global(parameters);

        let mut embed = PatchEmbed::<f32>::new(&config, max_patches, VISUAL_SCOPE);
        embed.update_plan(&plan);
        unsafe {
            let residual =
                std::slice::from_raw_parts(embed.bias_broadcast.data, max_patches * hidden);
            for m in 0..plan.total_patches {
                for j in 0..hidden {
                    let mut acc = bias[j];
                    for k in 0..4 {
                        acc +=
                            plan.interp_weights[m][k] * pos[plan.interp_indices[m][k] * hidden + j];
                    }
                    let got = residual[m * hidden + j];
                    assert!(
                        (got - acc).abs() < 1e-5,
                        "row {m} col {j}: got {got}, expect {acc}"
                    );
                }
            }
            for m in plan.total_patches..max_patches {
                assert_eq!(&residual[m * hidden..(m + 1) * hidden], &bias[..]);
            }
        }
    }

    /// Frame tiling: a t=3 video plan refills only the first frame and copies
    /// the rest; every row must stay bit-identical to the per-row fp32 golden
    /// reference computed over all plan rows.
    #[test]
    fn test_update_plan_video_tiling_matches_per_row_golden() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let num_pos = config.num_position_embeddings;
        let plan = plan_batch(&[[3, 4, 4]], &config); // 48 rows, 3 identical frames
        let max_patches = 50;

        let pos: Vec<f32> = (0..num_pos * hidden)
            .map(|i| (((i * 31) % 89) as f32 - 44.0) / 400.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            vec![0.0f32; hidden * 1536],
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        f32::init_global(parameters);

        let mut embed = PatchEmbed::<f32>::new(&config, max_patches, VISUAL_SCOPE);
        embed.update_plan(&plan);
        unsafe {
            let residual =
                std::slice::from_raw_parts(embed.bias_broadcast.data, max_patches * hidden);
            for m in 0..plan.total_patches {
                for j in 0..hidden {
                    let mut acc = bias[j];
                    for k in 0..4 {
                        acc +=
                            plan.interp_weights[m][k] * pos[plan.interp_indices[m][k] * hidden + j];
                    }
                    // Same fp32 accumulation order as update_plan: exact equality.
                    assert_eq!(residual[m * hidden + j], acc, "row {m} col {j}");
                }
            }
            for m in plan.total_patches..max_patches {
                assert_eq!(&residual[m * hidden..(m + 1) * hidden], &bias[..]);
            }
        }
    }

    /// Full chain: new -> update_plan -> forward -> queue replay, compared
    /// against the combined GEMM + bias + pos_embeds naive reference.
    #[test]
    fn test_patch_embed_end_to_end_with_pos_embed() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let num_pos = config.num_position_embeddings;
        let max_patches = 18;
        let active = 16;
        let plan = plan_batch(&[[1, 4, 4]], &config);
        assert_eq!(plan.total_patches, active);

        let weight: Vec<f32> = (0..hidden * patch_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 2500.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let pos: Vec<f32> = (0..num_pos * hidden)
            .map(|i| (((i * 31) % 89) as f32 - 44.0) / 400.0)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            weight.clone(),
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        f32::init_global(parameters);
        f32::init_operator_queue();

        let input: Vec<f32> = (0..max_patches * patch_dim)
            .map(|i| {
                if i < active * patch_dim {
                    (((i * 17) % 97) as f32 - 48.0) / 100.0
                } else {
                    0.0
                }
            })
            .collect();
        let pixel_values = Tensor::from_vec(
            vec![max_patches, patch_dim],
            input.clone(),
            "model.feature.pixel_values.output".to_string(),
        );

        let mut embed = PatchEmbed::<f32>::new(&config, max_patches, VISUAL_SCOPE);
        embed.update_plan(&plan);
        let output = embed.forward(&pixel_values, false);

        for op in f32::take_operator_queue() {
            op.run(0, 0, 0, active, 1, 0, &[], &mut vec![]);
        }

        unsafe {
            let out = std::slice::from_raw_parts(output.data, max_patches * hidden);
            for m in 0..active {
                for j in 0..hidden {
                    // residual = bias + interpolated pos_embeds (fp32)
                    let mut acc = bias[j];
                    for k in 0..4 {
                        acc +=
                            plan.interp_weights[m][k] * pos[plan.interp_indices[m][k] * hidden + j];
                    }
                    for k in 0..patch_dim {
                        acc += input[m * patch_dim + k] * weight[j * patch_dim + k];
                    }
                    let got = out[m * hidden + j];
                    assert!(
                        (got - acc).abs() <= 1e-3 * acc.abs().max(1.0),
                        "row {m} col {j}: got {got}, expect {acc}"
                    );
                }
            }
        }
    }

    /// f16 path: residual refill matches the fp32 reference computed from the
    /// same f16-rounded inputs (isolates the accumulation + final rounding).
    #[test]
    fn test_update_plan_f16_matches_fp32_reference() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let num_pos = config.num_position_embeddings;
        let max_patches = 18;
        let plan = plan_batch(&[[1, 4, 4]], &config);

        let pos: Vec<f16> = (0..num_pos * hidden)
            .map(|i| f16::from_f32((((i * 31) % 89) as f32 - 44.0) / 400.0))
            .collect();
        let bias: Vec<f16> = (0..hidden)
            .map(|j| f16::from_f32(((j * 13) % 29) as f32 / 100.0 - 0.14))
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            vec![f16::from_f32(0.0); hidden * 1536],
        );
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        f16::init_global(parameters);

        let mut embed = PatchEmbed::<f16>::new(&config, max_patches, VISUAL_SCOPE);
        embed.update_plan(&plan);
        unsafe {
            let residual =
                std::slice::from_raw_parts(embed.bias_broadcast.data, max_patches * hidden);
            for m in 0..plan.total_patches {
                for j in 0..hidden {
                    let mut acc = f32::from(bias[j]);
                    for k in 0..4 {
                        acc += plan.interp_weights[m][k]
                            * f32::from(pos[plan.interp_indices[m][k] * hidden + j]);
                    }
                    let got = f32::from(residual[m * hidden + j]);
                    assert!(
                        (got - acc).abs() <= 1e-3 * acc.abs().max(1.0),
                        "row {m} col {j}: got {got}, expect {acc}"
                    );
                }
            }
        }
    }
}
