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

use std::ops::{AddAssign, Neg, Sub};

use crate::config::VisionConfig;
use crate::kernel::common::matmul_params::MatMulParams;
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::num_traits::{Exp, NegInfinity, Sigmoid, Sqrt};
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
    /// `[max_patches, hidden_size]`, every row == bias; filled once at
    /// construction (outside the graph), read-only during replay.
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

        // Bind the loaded bias, tile it across all capacity rows once, then drop
        // the single-row view (the pool keeps the block alive).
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
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use std::collections::HashMap;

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
}
