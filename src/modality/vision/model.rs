//! Qwen3.5 vision encoder facade (modeling_qwen3_5.py L1114-L1197), the visual
//! counterpart of `modality::text_model::TextModel`: construction binds weights
//! and preallocates capacity buffers, `update_plan` fills the request tables
//! outside the graph, `forward` only enqueues operators, and the caller replays
//! the operator queue with `total_size = plan.total_patches`.
//!
//! Request state has a single owner: the `VisionPlan` is moved in (no field
//! clones); `cu_seqlens`/`max_seqlen`/`total_patches` are read through `plan()`.
//! ViT has no decode phase, so `forward` takes no `decode_only_flag` (the GEMM
//! always runs the prefill path), and `new` does not touch the global operator
//! queue — its lifecycle belongs to the caller/runtime, so composing this
//! submodel under a future multimodal Model never wipes a half-built graph.
//!
//! Extension seam: today `forward` emits only the PatchEmbed GEMM (bias +
//! interpolated pos_embeds already absorbed into its residual buffer). The
//! 27 VisionBlock loops will consume `rope_table()` + `plan().cu_seqlens` here
//! and the PatchMerger will finish the chain — not implemented yet.

use std::ops::{AddAssign, Neg, Sub};

use super::patch_embed::PatchEmbed;
use super::plan::VisionPlan;
use super::rotary::VisionRotary;
use crate::config::VisionConfig;
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::num_traits::{Exp, FromNumber, NegInfinity, Sigmoid, Sqrt};
use crate::tensor::{GlobalOperatorQueue, Tensor};

pub struct VisionModel<T>
where
    T: Copy + PartialOrd,
{
    patch_embed: PatchEmbed<T>,
    rotary: VisionRotary<T>,
    /// Sole owner of the request state; `None` until the first `update_plan`.
    plan: Option<VisionPlan>,
    max_patches: usize,
    scope_name: String,
}

impl<T> VisionModel<T>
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
    /// `scope` is the visual tower scope (`tensor_name::VISUAL_SCOPE`);
    /// `max_patches` caps the per-request patch row count and `max_grid` the
    /// full-resolution max(h, w) of any request grid (axial table capacity).
    pub fn new(config: &VisionConfig, max_patches: usize, max_grid: usize, scope: &str) -> Self {
        Self {
            patch_embed: PatchEmbed::new(config, max_patches, scope),
            rotary: VisionRotary::new(config, max_patches, max_grid, scope),
            plan: None,
            max_patches,
            scope_name: scope.to_string(),
        }
    }

    /// Fill the request tables (outside the graph, zero enqueue): the residual
    /// rows become bias + interpolated pos_embeds, the rope table gathers one
    /// (cos, sin) row per patch, then the plan is moved in as the sole request
    /// state. Capacity checks are delegated to the components.
    pub fn update_plan(&mut self, plan: VisionPlan) {
        debug_assert!(
            plan.total_patches <= self.max_patches,
            "{}: plan has {} patch rows but capacity is {}",
            self.scope_name,
            plan.total_patches,
            self.max_patches
        );
        self.patch_embed.update_plan(&plan);
        self.rotary.update_plan(&plan);
        self.plan = Some(plan);
    }

    /// Enqueue the vision graph. Currently a single MatMulAdd: patch projection
    /// + bias + pos_embeds, output `[max_patches, hidden_size]`. Replay with
    /// `op.run(0, 0, 0, plan.total_patches, cpu_num, thread_id, &[], &mut vec![])`;
    /// padded rows keep the bias baseline and are never consumed downstream.
    pub fn forward(&self, pixel_values: &Tensor<T>) -> Tensor<T> {
        debug_assert!(self.plan.is_some(), "forward called before update_plan");
        self.patch_embed.forward(pixel_values, false)
    }

    /// The current request plan (cu_seqlens / max_seqlen / total_patches /
    /// grid_thw); `None` before the first `update_plan`.
    pub fn plan(&self) -> Option<&VisionPlan> {
        self.plan.as_ref()
    }

    /// The per-request axial rope table, future VisionBlock attention input.
    pub fn rope_table(&self) -> &Tensor<T> {
        self.rotary.table()
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::modality::vision::plan::plan_batch;
    use crate::transformer::rope::AxialRotaryEmbedding;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use std::collections::HashMap;
    use std::f16;

    const PIXEL_VALUES_NAME: &str = "model.feature.pixel_values.output";

    fn synthetic_parameters(
        hidden: usize,
        num_pos: usize,
    ) -> (HashMap<String, Vec<f32>>, Vec<f32>, Vec<f32>) {
        let weight: Vec<f32> = (0..hidden * 1536)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 2500.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let pos: Vec<f32> = (0..num_pos * hidden)
            .map(|i| (((i * 31) % 89) as f32 - 44.0) / 400.0)
            .collect();
        let mut parameters = HashMap::new();
        parameters.insert(format!("{VISUAL_SCOPE}.patch_embed.proj.weight"), weight);
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.bias"),
            bias.clone(),
        );
        parameters.insert(format!("{VISUAL_SCOPE}.pos_embed.weight"), pos.clone());
        (parameters, bias, pos)
    }

    /// update_plan orchestrates both components and owns the plan: plan()
    /// fields round-trip without clones, the rope table matches the axial
    /// gather golden, and the residual refill is observed through the public
    /// path (zero proj weight => replay output IS bias + pos_embeds).
    #[test]
    fn test_update_plan_orchestration_golden() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let head_dim = hidden / config.num_heads;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let (mut parameters, bias, pos) =
            synthetic_parameters(hidden, config.num_position_embeddings);
        // Zero the projection so the replayed GEMM emits the residual verbatim.
        parameters.insert(
            format!("{VISUAL_SCOPE}.patch_embed.proj.weight"),
            vec![0.0f32; hidden * patch_dim],
        );
        f32::init_global(parameters);
        f32::init_operator_queue();

        let plan = plan_batch(&[[1, 4, 4]], &config); // 16 rows
        let mut model = VisionModel::<f32>::new(&config, 20, 8, VISUAL_SCOPE);
        assert!(model.plan().is_none());
        model.update_plan(plan.clone());

        let stored = model.plan().unwrap();
        assert_eq!(stored.total_patches, 16);
        assert_eq!(stored.cu_seqlens, vec![0, 16]);
        assert_eq!(stored.max_seqlen, 16);
        assert_eq!(stored.grid_thw, vec![[1, 4, 4]]);

        let expect =
            AxialRotaryEmbedding::new(head_dim, 8, None).forward::<f32>(&plan.position_ids);
        unsafe {
            let got = std::slice::from_raw_parts(model.rope_table().data, 20 * head_dim);
            assert_eq!(&got[..16 * head_dim], &expect[..]);
        }

        let pixel_values = Tensor::from_vec(
            vec![20, patch_dim],
            vec![0.0f32; 20 * patch_dim],
            PIXEL_VALUES_NAME.to_string(),
        );
        let output = model.forward(&pixel_values);
        // Replay ALL capacity rows (zero weight + zero input => output is the
        // residual verbatim), so the padded rows expose the construction-time
        // bias baseline through the public path. Runtime replays only
        // total_patches rows; padded output rows are never consumed.
        for op in f32::take_operator_queue() {
            op.run(0, 0, 0, 20, 1, 0, &[], &mut vec![]);
        }
        unsafe {
            let out = std::slice::from_raw_parts(output.data, 20 * hidden);
            for m in 0..16 {
                for j in 0..hidden {
                    let mut acc = bias[j];
                    for k in 0..4 {
                        acc +=
                            plan.interp_weights[m][k] * pos[plan.interp_indices[m][k] * hidden + j];
                    }
                    assert!((out[m * hidden + j] - acc).abs() < 1e-5, "row {m} col {j}");
                }
            }
            // Padded residual rows keep the construction-time bias baseline.
            for m in 16..20 {
                assert_eq!(&out[m * hidden..(m + 1) * hidden], &bias[..]);
            }
        }
    }

    /// Full chain: new -> update_plan -> forward -> queue replay, active rows
    /// match the naive GEMM + bias + pos_embeds reference; capacity 18 / active
    /// 16 exercises the padded-row contract.
    #[test]
    fn test_forward_end_to_end_f32() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let max_patches = 18;
        let active = 16;
        let (parameters, bias, pos) = synthetic_parameters(hidden, config.num_position_embeddings);
        let weight = parameters
            .get(&format!("{VISUAL_SCOPE}.patch_embed.proj.weight"))
            .unwrap()
            .clone();
        f32::init_global(parameters);
        f32::init_operator_queue();

        let plan = plan_batch(&[[1, 4, 4]], &config);
        assert_eq!(plan.total_patches, active);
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
            PIXEL_VALUES_NAME.to_string(),
        );

        let mut model = VisionModel::<f32>::new(&config, max_patches, 8, VISUAL_SCOPE);
        model.update_plan(plan.clone());
        let output = model.forward(&pixel_values);
        assert_eq!(output.shape, vec![max_patches, hidden]);

        for op in f32::take_operator_queue() {
            op.run(0, 0, 0, active, 1, 0, &[], &mut vec![]);
        }

        unsafe {
            let out = std::slice::from_raw_parts(output.data, max_patches * hidden);
            for m in 0..active {
                for j in 0..hidden {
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

    /// Multi-image batch: cu_seqlens [0, 16, 20, 24], every active row matches
    /// the naive reference across both grids.
    #[test]
    fn test_forward_multi_image_batch() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let max_patches = 24;
        let (parameters, bias, pos) = synthetic_parameters(hidden, config.num_position_embeddings);
        let weight = parameters
            .get(&format!("{VISUAL_SCOPE}.patch_embed.proj.weight"))
            .unwrap()
            .clone();
        f32::init_global(parameters);
        f32::init_operator_queue();

        let plan = plan_batch(&[[1, 4, 4], [2, 2, 2]], &config);
        assert_eq!(plan.total_patches, 24);
        assert_eq!(plan.cu_seqlens, vec![0, 16, 20, 24]);
        let input: Vec<f32> = (0..max_patches * patch_dim)
            .map(|i| (((i * 17) % 97) as f32 - 48.0) / 100.0)
            .collect();
        let pixel_values = Tensor::from_vec(
            vec![max_patches, patch_dim],
            input.clone(),
            PIXEL_VALUES_NAME.to_string(),
        );

        let mut model = VisionModel::<f32>::new(&config, max_patches, 8, VISUAL_SCOPE);
        model.update_plan(plan.clone());
        let output = model.forward(&pixel_values);
        assert_eq!(model.plan().unwrap().cu_seqlens, vec![0, 16, 20, 24]);

        for op in f32::take_operator_queue() {
            op.run(0, 0, 0, 24, 1, 0, &[], &mut vec![]);
        }

        unsafe {
            let out = std::slice::from_raw_parts(output.data, max_patches * hidden);
            for m in 0..24 {
                for j in 0..hidden {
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

    /// f16 instantiation of the full chain, compared against the fp32 reference
    /// computed from the same f16-rounded inputs (isolates kernel rounding).
    #[test]
    fn test_forward_end_to_end_f16() {
        let config = VisionConfig::default();
        let hidden = config.hidden_size;
        let patch_dim =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let max_patches = 18;
        let active = 16;
        let (parameters_f32, _, _) = synthetic_parameters(hidden, config.num_position_embeddings);
        let mut parameters: HashMap<String, Vec<f16>> = HashMap::new();
        for (name, values) in parameters_f32 {
            parameters.insert(name, values.iter().map(|&v| f16::from_f32(v)).collect());
        }
        let weight: Vec<f16> = parameters
            .get(&format!("{VISUAL_SCOPE}.patch_embed.proj.weight"))
            .unwrap()
            .clone();
        let bias: Vec<f16> = parameters
            .get(&format!("{VISUAL_SCOPE}.patch_embed.proj.bias"))
            .unwrap()
            .clone();
        let pos: Vec<f16> = parameters
            .get(&format!("{VISUAL_SCOPE}.pos_embed.weight"))
            .unwrap()
            .clone();
        f16::init_global(parameters);
        f16::init_operator_queue();

        let plan = plan_batch(&[[1, 4, 4]], &config);
        let input: Vec<f16> = (0..max_patches * patch_dim)
            .map(|i| {
                if i < active * patch_dim {
                    f16::from_f32((((i * 17) % 97) as f32 - 48.0) / 100.0)
                } else {
                    f16::from_f32(0.0)
                }
            })
            .collect();
        let pixel_values = Tensor::from_vec(
            vec![max_patches, patch_dim],
            input.clone(),
            PIXEL_VALUES_NAME.to_string(),
        );

        let mut model = VisionModel::<f16>::new(&config, max_patches, 8, VISUAL_SCOPE);
        model.update_plan(plan.clone());
        let output = model.forward(&pixel_values);

        for op in f16::take_operator_queue() {
            op.run(0, 0, 0, active, 1, 0, &[], &mut vec![]);
        }

        unsafe {
            let out = std::slice::from_raw_parts(output.data, max_patches * hidden);
            for m in 0..active {
                for j in 0..hidden {
                    let mut acc = f32::from(bias[j]);
                    for k in 0..4 {
                        acc += plan.interp_weights[m][k]
                            * f32::from(pos[plan.interp_indices[m][k] * hidden + j]);
                    }
                    for k in 0..patch_dim {
                        acc += f32::from(input[m * patch_dim + k])
                            * f32::from(weight[j * patch_dim + k]);
                    }
                    let got = f32::from(out[m * hidden + j]);
                    // The f16 MatMulAdd specialization accumulates in FP16
                    // (AVX-512 FP16 micro-kernel); over K=1536 the drift is
                    // ~3e-3, so use the repo's f16 GEMM tolerance precedent.
                    assert!(
                        (got - acc).abs() <= 1e-2 * acc.abs().max(1.0),
                        "row {m} col {j}: got {got}, expect {acc}"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "capacity")]
    fn test_update_plan_over_capacity_panics() {
        let config = VisionConfig::default();
        f32::init_global(HashMap::new());
        let plan = plan_batch(&[[1, 4, 4]], &config); // 16 rows
        let mut model = VisionModel::<f32>::new(&config, 8, 8, VISUAL_SCOPE);
        model.update_plan(plan);
    }
}
