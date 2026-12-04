//! Qwen3.5 视觉静态图所有者：读入图片 → 送入 encoder 之前的全链路。
//!
//! 三时点纪律（与 `VisionModel` 门面同构）：
//! - 构造期：容量按单图最大尺寸一次派生（`max_patches_per_image` /
//!   `max_grid_side`），pixel_values 走池分配，图外侧缓冲（params 块 /
//!   平铺 taps 表 / 每线程 scratch）reserve 固定容量并捕获指针；入队
//!   `ImagePreprocess` + `VisionModel::forward`（MatMulAdd），随后
//!   `take_operator_queue` 导出自有视觉图（恰 2 算子）。
//! - 每请求 `update`/`update_path`：图外单线程解码 + 规划 + 填表 +
//!   `model.update_plan`（残差填充 + rope gather），零入队。
//! - 回放期：调用方（VisionExecutor）迭代 `operators()`，
//!   `op.run(0, 0, 0, total_patches, thread_num, tid, &[], &mut vec![])`。
//!
//! 前置条件：`f32::init_global`（权重已加载）+ `f32::init_operator_queue`
//! 且队列为空（视觉图独立构建，take 会拿走队列全部内容）。
//! 单图顺序：两次 update 之间须完成重放与输出消费；源图字节由本
//! processor 持有（`source`），replay 期间不移动。

use std::path::Path;
use std::sync::Arc;

use super::model::VisionModel;
use super::plan::{plan_batch as vision_plan_batch, VisionPlan};
use crate::config::VisionConfig;
use crate::feature::kernel::{build_taps, flatten_taps, plan_batch as feature_plan_batch};
use crate::feature::{FeatureMeta, OwnedRgbImage, PreprocessConfig, RgbImage};
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::operator::image_preprocess::{ImagePreprocess, ImagePreprocessParams};
use crate::operator::Operator;
use crate::tensor::{GlobalOperatorQueue, Tensor};

pub struct VisionProcessor {
    preprocess: PreprocessConfig,
    vision_config: VisionConfig,
    model: VisionModel<f32>,
    /// `[max_patches, patch_dim]` 容量张量（池，构造期一次分配）。
    pixel_values: Tensor<f32>,
    /// `[max_patches, hidden_size]` PatchEmbed 输出（forward 返回持有）。
    hidden: Tensor<f32>,
    /// 导出的视觉图：恰 [ImagePreprocess, MatMulAdd]。
    operators: Arc<[Operator<f32>]>,
    /// 当前请求源图字节（图外解码分配允许；replay 期间不移动）。
    source: Option<OwnedRgbImage>,
    /// 图外侧缓冲：以下指针全部构造期捕获，跨请求稳定。
    params: Box<ImagePreprocessParams>,
    x_idx: Vec<usize>,
    x_w: Vec<f32>,
    y_idx: Vec<usize>,
    y_w: Vec<f32>,
    /// `[thread_num, 4*p]` 每线程水平 pass scratch。
    hbuf: Vec<f32>,
    thread_num: usize,
    max_patches: usize,
    meta: Option<FeatureMeta>,
}

impl VisionProcessor {
    /// 构造视觉静态图。`thread_num` 须与回放线程数一致（hbuf 每线程段）；
    /// `scope` 为视觉塔 scope（`tensor_name::VISUAL_SCOPE`）。
    pub fn new(
        preprocess: PreprocessConfig,
        vision: &VisionConfig,
        thread_num: usize,
        scope: &str,
    ) -> Self {
        let thread_num = thread_num.max(1);
        let p = preprocess.patch_size;
        let m = preprocess.merge_size;
        let t = preprocess.temporal_patch_size;
        assert!(p > 0 && m > 0 && t > 0);
        assert_eq!(
            preprocess.patch_dim(),
            vision.in_channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size,
            "preprocess patch_dim must match vision config"
        );
        assert_eq!(
            (p, m, t),
            (
                vision.patch_size,
                vision.spatial_merge_size,
                vision.temporal_patch_size
            ),
            "preprocess patch/merge/temporal must match vision config"
        );

        let max_patches = preprocess.max_patches_per_image();
        let max_grid = preprocess.max_grid_side();
        assert!(
            max_patches >= m * m && max_grid >= m,
            "pixel budget too small for a minimal {m}x{m} patch grid"
        );
        let patch_dim = preprocess.patch_dim();

        // 容量张量：池按名复用，构造期一次分配到单图上界。
        let pixel_values = Tensor::<f32>::from_mem_pool(
            vec![max_patches, patch_dim],
            crate::feature::PIXEL_VALUES_TENSOR_NAME.to_string(),
        );

        // 图外侧缓冲：reserve 固定容量，update 期只 clear+extend 禁 realloc。
        // taps 表按全分辨率像素长边派生（每输出坐标连续 4 项）。
        let tap_capacity = max_grid * p * 4;
        let mut x_idx = Vec::with_capacity(tap_capacity);
        let mut x_w = Vec::with_capacity(tap_capacity);
        let mut y_idx = Vec::with_capacity(tap_capacity);
        let mut y_w = Vec::with_capacity(tap_capacity);
        let mut params = Box::new(ImagePreprocessParams::empty());
        let mut hbuf = vec![0.0f32; thread_num * 4 * p];

        let mut affine_a = [0.0f32; 3];
        let mut affine_b = [0.0f32; 3];
        for c in 0..3 {
            affine_a[c] = preprocess.rescale_factor / preprocess.image_std[c];
            affine_b[c] = -preprocess.image_mean[c] / preprocess.image_std[c];
        }

        let preprocess_op = ImagePreprocess::new(
            &mut *params,
            x_idx.as_ptr(),
            x_w.as_ptr(),
            y_idx.as_ptr(),
            y_w.as_ptr(),
            hbuf.as_mut_ptr(),
            pixel_values.data,
            affine_a,
            affine_b,
            p,
            m,
            t,
            patch_dim,
        );
        f32::with_operator_queue(|q| q.push(Operator::ImagePreprocess(preprocess_op)));

        // 构图期引导 plan（最小合法网格）：forward 的 debug_assert 要求
        // plan 已就位；首个真实 update 会整体重填残差与 rope 表。
        let mut model = VisionModel::<f32>::new(vision, max_patches, max_grid, scope);
        model.update_plan(vision_plan_batch(&[[1, m, m]], vision));
        let hidden = model.forward(&pixel_values);

        let operators: Arc<[Operator<f32>]> = f32::take_operator_queue().into();
        debug_assert_eq!(operators.len(), 2);
        debug_assert_eq!(operators[0].kind(), "ImagePreprocess");
        debug_assert_eq!(operators[1].kind(), "MatMulAdd");

        Self {
            preprocess,
            vision_config: vision.clone(),
            model,
            pixel_values,
            hidden,
            operators,
            source: None,
            params,
            x_idx,
            x_w,
            y_idx,
            y_w,
            hbuf,
            thread_num,
            max_patches,
            meta: None,
        }
    }

    /// 每请求填表（已解码视图入口）：字节复制进自有 source 保证指针
    /// 跨 replay 稳定。零入队。
    pub fn update(&mut self, img: &RgbImage) -> anyhow::Result<()> {
        self.update_owned(OwnedRgbImage {
            width: img.width,
            height: img.height,
            data: img.data.to_vec(),
        })
    }

    /// 每请求填表（磁盘入口）：单线程解码 + 规划 + 填表。零入队。
    pub fn update_path(&mut self, path: impl AsRef<Path>) -> anyhow::Result<()> {
        self.update_owned(crate::feature::load_image(path)?)
    }

    fn update_owned(&mut self, owned: OwnedRgbImage) -> anyhow::Result<()> {
        let cfg = &self.preprocess;
        let view = owned.as_rgb_image();
        let (plans, total) = feature_plan_batch(&[view], cfg)?;
        let plan = &plans[0];
        if total > self.max_patches {
            anyhow::bail!(
                "image needs {total} patch rows but capacity is {} (min≈max pixel budget?)",
                self.max_patches
            );
        }

        // 系数表：图外计算，容量断言后 clear+extend（禁 realloc）。
        let (xi, xw) = flatten_taps(&build_taps(owned.width, plan.resized_w));
        let (yi, yw) = flatten_taps(&build_taps(owned.height, plan.resized_h));
        if xi.len() > self.x_idx.capacity() || yi.len() > self.y_idx.capacity() {
            anyhow::bail!(
                "taps table {} / {} exceeds reserved capacity {}",
                xi.len(),
                yi.len(),
                self.x_idx.capacity()
            );
        }
        let (xp, yp) = (self.x_idx.as_ptr(), self.y_idx.as_ptr());
        self.x_idx.clear();
        self.x_idx.extend_from_slice(&xi);
        self.x_w.clear();
        self.x_w.extend_from_slice(&xw);
        self.y_idx.clear();
        self.y_idx.extend_from_slice(&yi);
        self.y_w.clear();
        self.y_w.extend_from_slice(&yw);
        debug_assert_eq!(self.x_idx.as_ptr(), xp, "x taps buffer reallocated");
        debug_assert_eq!(self.y_idx.as_ptr(), yp, "y taps buffer reallocated");

        // 源图字节落位（heap 指针跨 move 稳定），再写参数块。
        self.source = Some(owned);
        let src = self.source.as_ref().unwrap();
        let m = cfg.merge_size;
        *self.params = ImagePreprocessParams {
            src_ptr: src.data.as_ptr(),
            src_w: src.width,
            src_h: src.height,
            resized_h: plan.resized_h,
            resized_w: plan.resized_w,
            hb_count: plan.grid[1] / m,
            wb_count: plan.grid[2] / m,
            rows: total,
        };

        // encoder 侧请求表：残差填充 + rope gather（图外，零入队）。
        self.model
            .update_plan(vision_plan_batch(&[plan.grid], &self.vision_config));
        let merge_unit = m * m;
        self.meta = Some(FeatureMeta {
            grid_thw: plan.grid,
            patch_dim: cfg.patch_dim(),
            num_llm_tokens: total / merge_unit,
            total_patches: total,
        });
        Ok(())
    }

    /// PatchEmbed 输出 `[max_patches, hidden_size]`，活跃行 = total_patches()。
    pub fn output(&self) -> &Tensor<f32> {
        &self.hidden
    }

    /// 每请求 axial rope 表（未来 VisionBlock attention 输入）。
    pub fn rope_table(&self) -> &Tensor<f32> {
        self.model.rope_table()
    }

    /// 当前请求 encoder plan（cu_seqlens / max_seqlen / grid_thw）。
    pub fn plan(&self) -> Option<&VisionPlan> {
        self.model.plan()
    }

    /// 当前请求元信息；首次 update 前为 None。
    pub fn meta(&self) -> Option<FeatureMeta> {
        self.meta
    }

    /// 本图 patch 行数（回放 total_size）；未 update 时为 0。
    pub fn total_patches(&self) -> usize {
        self.meta.map(|m| m.total_patches).unwrap_or(0)
    }

    /// 本图 Merger 压缩后的 LLM token 数。
    pub fn num_llm_tokens(&self) -> usize {
        self.meta.map(|m| m.num_llm_tokens).unwrap_or(0)
    }

    pub fn pixel_values(&self) -> &Tensor<f32> {
        &self.pixel_values
    }

    /// 导出的视觉图（worker 线程克隆 Arc 后 SPMD 迭代）。
    pub fn operators(&self) -> &Arc<[Operator<f32>]> {
        &self.operators
    }

    pub fn thread_num(&self) -> usize {
        self.thread_num
    }

    pub fn max_patches(&self) -> usize {
        self.max_patches
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::kernel::fill_pixel_values;
    use crate::transformer::tensor_name::VISUAL_SCOPE;
    use rand::RngExt;
    use std::collections::HashMap;

    /// 合成权重（model.rs 测试同款），返回 (weight, bias, pos) 供朴素参考。
    fn init_weights(vision: &VisionConfig) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let hidden = vision.hidden_size;
        let patch_dim =
            vision.in_channels * vision.temporal_patch_size * vision.patch_size * vision.patch_size;
        let weight: Vec<f32> = (0..hidden * patch_dim)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) / 2500.0)
            .collect();
        let bias: Vec<f32> = (0..hidden)
            .map(|j| ((j * 13) % 29) as f32 / 100.0 - 0.14)
            .collect();
        let pos: Vec<f32> = (0..vision.num_position_embeddings * hidden)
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
        (weight, bias, pos)
    }

    fn small_budget() -> PreprocessConfig {
        PreprocessConfig {
            max_pixels: Some(64 * 64),
            ..Default::default()
        }
    }

    fn random_image(w: usize, h: usize) -> Vec<u8> {
        let mut rng = rand::rng();
        (0..w * h * 3)
            .map(|_| rng.random_range(0..=255u8))
            .collect()
    }

    /// 单线程顺序回放视觉图（与 executor 的 SPMD 回放同一入口契约）。
    fn replay(processor: &VisionProcessor) {
        let total = processor.total_patches();
        let mut slots = Vec::new();
        for op in processor.operators().iter() {
            op.run(0, 0, 0, total, 1, 0, &[], &mut slots);
        }
    }

    /// 朴素参考：kernel 直算像素 + 逐行点积 GEMM + bias + 插值 pos_embeds。
    fn reference_hidden(
        data: &[u8],
        w: usize,
        h: usize,
        cfg: &PreprocessConfig,
        vision: &VisionConfig,
        weight: &[f32],
        bias: &[f32],
        pos: &[f32],
    ) -> (Vec<f32>, Vec<f32>, usize) {
        let img = RgbImage::new(w, h, data);
        let (plans, total) = feature_plan_batch(&[img], cfg).unwrap();
        let patch_dim = cfg.patch_dim();
        let mut pixels = vec![0.0f32; total * patch_dim];
        fill_pixel_values(&img, &plans[0], cfg, &mut pixels);

        let plan = vision_plan_batch(&[plans[0].grid], vision);
        let hidden_size = vision.hidden_size;
        let mut out = vec![0.0f32; total * hidden_size];
        for r in 0..total {
            for j in 0..hidden_size {
                let mut acc = bias[j];
                for k in 0..4 {
                    acc += plan.interp_weights[r][k]
                        * pos[plan.interp_indices[r][k] * hidden_size + j];
                }
                for k in 0..patch_dim {
                    acc += pixels[r * patch_dim + k] * weight[j * patch_dim + k];
                }
                out[r * hidden_size + j] = acc;
            }
        }
        (pixels, out, total)
    }

    #[test]
    fn end_to_end_golden_single_thread() {
        let vision = VisionConfig::default();
        let (weight, bias, pos) = init_weights(&vision);
        let cfg = small_budget();
        let mut processor = VisionProcessor::new(cfg.clone(), &vision, 1, VISUAL_SCOPE);

        let data = random_image(64, 64);
        processor.update(&RgbImage::new(64, 64, &data)).unwrap();
        assert_eq!(processor.total_patches(), 16);
        assert_eq!(processor.num_llm_tokens(), 4);
        replay(&processor);

        let (pixels, expect, total) =
            reference_hidden(&data, 64, 64, &cfg, &vision, &weight, &bias, &pos);
        unsafe {
            let got_pixels =
                std::slice::from_raw_parts(processor.pixel_values().data, total * cfg.patch_dim());
            assert_eq!(got_pixels, pixels.as_slice());
            let got =
                std::slice::from_raw_parts(processor.output().data, total * vision.hidden_size);
            for (i, (&a, &b)) in got.iter().zip(expect.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                    "elem {i}: got {a}, expect {b}"
                );
            }
        }
    }

    #[test]
    fn sequential_two_images_no_residue() {
        let vision = VisionConfig::default();
        let (weight, bias, pos) = init_weights(&vision);
        let cfg = small_budget();
        let mut processor = VisionProcessor::new(cfg.clone(), &vision, 2, VISUAL_SCOPE);

        // 图 A：64×64 → 16 行；图 B：96×64 超预算缩小 → 32×64 → 8 行。
        let da = vec![128u8; 64 * 64 * 3];
        let db = random_image(96, 64);
        processor.update(&RgbImage::new(64, 64, &da)).unwrap();
        assert_eq!(processor.total_patches(), 16);
        replay(&processor);

        processor.update(&RgbImage::new(96, 64, &db)).unwrap();
        assert_eq!(processor.total_patches(), 8);
        assert_eq!(processor.meta().unwrap().grid_thw, [1, 2, 4]);
        replay(&processor);

        let (pixels, expect, total) =
            reference_hidden(&db, 96, 64, &cfg, &vision, &weight, &bias, &pos);
        assert_eq!(total, 8);
        unsafe {
            let got_pixels =
                std::slice::from_raw_parts(processor.pixel_values().data, total * cfg.patch_dim());
            assert_eq!(got_pixels, pixels.as_slice());
            let got =
                std::slice::from_raw_parts(processor.output().data, total * vision.hidden_size);
            for (i, (&a, &b)) in got.iter().zip(expect.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                    "elem {i}: got {a}, expect {b}"
                );
            }
        }
    }

    #[test]
    fn graph_structure_and_update_enqueues_nothing() {
        let vision = VisionConfig::default();
        init_weights(&vision);
        let cfg = small_budget();
        let processor = VisionProcessor::new(cfg, &vision, 1, VISUAL_SCOPE);

        let kinds: Vec<&str> = processor.operators().iter().map(|op| op.kind()).collect();
        assert_eq!(kinds, vec!["ImagePreprocess", "MatMulAdd"]);
        // 导出后全局队列已清空。
        assert!(f32::take_operator_queue().is_empty());

        let mut processor = processor;
        let data = vec![77u8; 64 * 64 * 3];
        processor.update(&RgbImage::new(64, 64, &data)).unwrap();
        assert_eq!(f32::with_operator_queue(|q| q.len()), 0);
        assert_eq!(processor.operators().len(), 2);
    }

    #[test]
    fn update_path_matches_update_bitwise() {
        let vision = VisionConfig::default();
        init_weights(&vision);
        let cfg = small_budget();
        let mut processor = VisionProcessor::new(cfg, &vision, 1, VISUAL_SCOPE);

        let data = random_image(64, 64);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("img.png");
        let mut buf = image::RgbImage::new(64, 64);
        for (px, chunk) in buf.pixels_mut().zip(data.chunks_exact(3)) {
            *px = image::Rgb([chunk[0], chunk[1], chunk[2]]);
        }
        buf.save(&path).unwrap();

        processor.update(&RgbImage::new(64, 64, &data)).unwrap();
        replay(&processor);
        let n = processor.total_patches() * vision.hidden_size;
        let expect = unsafe { std::slice::from_raw_parts(processor.output().data, n) }.to_vec();

        processor.update_path(&path).unwrap();
        replay(&processor);
        let got = unsafe { std::slice::from_raw_parts(processor.output().data, n) };
        assert_eq!(got, expect.as_slice());
    }

    #[test]
    fn over_capacity_is_err_and_processor_stays_usable() {
        let vision = VisionConfig::default();
        init_weights(&vision);
        // min≈max 病态预算：ceil 分支可越界，update 期容量断言兜底。
        let cfg = PreprocessConfig {
            min_pixels: Some(64 * 64),
            max_pixels: Some(64 * 64),
            ..Default::default()
        };
        let mut processor = VisionProcessor::new(cfg, &vision, 1, VISUAL_SCOPE);
        assert_eq!(processor.max_patches(), 16);

        let data = vec![9u8; 37 * 53 * 3];
        assert!(processor.update(&RgbImage::new(37, 53, &data)).is_err());

        // 报错后仍可继续处理合法图。
        let ok = vec![50u8; 64 * 64 * 3];
        processor.update(&RgbImage::new(64, 64, &ok)).unwrap();
        assert_eq!(processor.total_patches(), 16);
        replay(&processor);
    }
}
