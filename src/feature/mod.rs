//! Qwen3.5 图像预处理 feature 模块：磁盘图片 → `pixel_values` Tensor。
//!
//! 链路：[`load_image`] 解码（PNG/JPEG → HWC u8）→ [`kernel`] 融合内核
//! （smart_resize 规划 + patch 局部双三次 + 仿射后置 + t=2 等值帧块复制）
//! → 直写内存池 Tensor。全链路只有解码 u8 与输出 tensor 两份大缓冲。
//!
//! 输出契约（由 `scripts/qwen3_5/modeling_qwen3_5.py` 的
//! `Qwen3_5VisionPatchEmbed.forward` 里 `view(-1, C, T, P, P)` 反推）：
//! - `pixel_values`：`[total_patches, C*T*P*P = 1536]`，每行按 `[C,T,Ph,Pw]`
//!   行主序展平；行序 `grid_t → (gh/m) → (gw/m) → mh → mw`；
//! - `grid_thw`：每图 `[grid_t, grid_h, grid_w]`，单位为 patch；
//! - `num_llm_tokens`：每图 `grid.prod() / merge²`，即 Merger 压缩后占用
//!   `<|image_pad|>` 的个数（对齐 `get_image_features` 的 split_sizes）。
//!
//! 2 帧一组 = 视频兼容契约：PatchEmbed 为 Conv3d(kernel=(2,16,16))，时间维
//! 一次消费 2 帧，图像与视频共用同一编码器，故静态图原样复制一份模拟时间维
//! （grid_t=1），两帧逐位相同。参考：
//! <https://wqh011128.github.io/blog/2026/03/09/qwen3vl.html>（4.1.1/4.2）。
//!
//! 边界：ViT 前向（PatchEmbed/pos_embed/RoPE/VisionBlock/Merger）不在本模块。
//!
//! 前置条件：输出走全局内存池，调用提取接口前须 `f32::init_global(...)`
//! （与静态图运行时一致）。
//!
//! 本模块同时承载按模型自动加载的通用组件（原 `src/auto`）：
//! [`AutoConfig`] / [`AutoTokenizer`] / [`ChatTemplate`] / [`load_tiktoken`]。

pub mod chat_template;
mod config;
pub mod configuration;
mod image;
pub mod kernel;
pub mod tokenizer;

pub use chat_template::ChatTemplate;
pub use config::{PreprocessConfig, SizeDict};
pub use configuration::AutoConfig;
pub use image::{load_image, OwnedRgbImage, RgbImage};
pub use kernel::smart_resize;
pub use tokenizer::{load_tiktoken, AutoTokenizer};

use std::path::Path;

use crate::config::vision_config::VisionConfig;
use crate::tensor::Tensor;

/// 输出 tensor 名：须命中 mem_pool `REGEX_SET` 的 `model.*\.output` 模式。
pub(crate) const PIXEL_VALUES_TENSOR_NAME: &str = "model.feature.pixel_values.output";

/// 图像特征提取门面：配置 + 预处理 + Tensor 包装。
#[derive(Debug, Clone)]
pub struct ImageFeatureExtractor {
    pub config: PreprocessConfig,
}

/// 预处理输出：模型视觉编码器的输入契约。
/// （`Tensor<f32>` 未实现 Debug，故不派生 Debug。）
#[derive(Clone)]
pub struct FeatureOutput {
    /// `[total_patches, patch_dim]`，行主序展平 patch 序列。
    pub pixel_values: Tensor<f32>,
    /// 每图 `[grid_t, grid_h, grid_w]`（patch 单位）。
    pub grid_thw: Vec<[usize; 3]>,
    /// 每 patch 特征维度 = `C * temporal_patch_size * patch_size²`。
    pub patch_dim: usize,
    /// 每图 Merger 压缩后的 LLM token 数 = `grid.prod() / merge²`。
    pub num_llm_tokens: Vec<usize>,
}

impl FeatureOutput {
    /// patch 总行数。
    pub fn total_patches(&self) -> usize {
        self.pixel_values.shape[0]
    }
}

/// 单图预处理元信息（标量版 FeatureOutput 元数据）：供静态图管线
/// 每请求 update 后收集，不含 tensor 本体。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureMeta {
    /// `[grid_t, grid_h, grid_w]`（patch 单位），单图恒 `grid_t = 1`。
    pub grid_thw: [usize; 3],
    /// 每 patch 特征维度 = `C * temporal_patch_size * patch_size²`。
    pub patch_dim: usize,
    /// Merger 压缩后的 LLM token 数 = `grid.prod() / merge²`。
    pub num_llm_tokens: usize,
    /// 本图 patch 行数 = `grid.prod()`。
    pub total_patches: usize,
}

impl ImageFeatureExtractor {
    /// 从模型目录加载预处理配置（嵌套 processor_config.json 优先）。
    pub fn from_pretrained(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        Ok(Self {
            config: PreprocessConfig::load_from_dir(model_dir)?,
        })
    }

    /// 由视觉编码器超参构造（无 preprocessor_config.json 时的便捷路径）。
    pub fn from_vision_config(cfg: &VisionConfig) -> Self {
        Self {
            config: PreprocessConfig::from_vision_params(
                cfg.patch_size,
                cfg.spatial_merge_size,
                cfg.temporal_patch_size,
            ),
        }
    }

    /// 由显式配置构造。
    pub fn from_config(config: PreprocessConfig) -> Self {
        Self { config }
    }

    /// 预处理单张已解码图像。
    pub fn extract(&self, img: &RgbImage) -> anyhow::Result<FeatureOutput> {
        self.extract_images(&[*img])
    }

    /// 从磁盘解码并预处理单张图像。
    pub fn extract_path(&self, path: impl AsRef<Path>) -> anyhow::Result<FeatureOutput> {
        let owned = load_image(path)?;
        self.extract(&owned.as_rgb_image())
    }

    /// 从磁盘解码并预处理一批图像，`pixel_values` 按图像顺序拼接。
    pub fn extract_paths<P: AsRef<Path>>(&self, paths: &[P]) -> anyhow::Result<FeatureOutput> {
        let owned: Vec<OwnedRgbImage> = paths
            .iter()
            .map(load_image)
            .collect::<anyhow::Result<_>>()?;
        let views: Vec<RgbImage> = owned.iter().map(|o| o.as_rgb_image()).collect();
        self.extract_images(&views)
    }

    /// 批量核心路径：静态规划 → 一次预分配整批 tensor → 逐图融合直写。
    pub fn extract_images(&self, images: &[RgbImage]) -> anyhow::Result<FeatureOutput> {
        if images.is_empty() {
            anyhow::bail!("extract_images got no images");
        }
        let cfg = &self.config;
        let (plans, total_patches) = kernel::plan_batch(images, cfg)?;
        let patch_dim = cfg.patch_dim();

        let pixel_values = Tensor::<f32>::from_mem_pool(
            vec![total_patches, patch_dim],
            PIXEL_VALUES_TENSOR_NAME.to_string(),
        );
        // 各图写不相交行段；段长由 plan 保证，fill 内另有断言。
        let dst =
            unsafe { std::slice::from_raw_parts_mut(pixel_values.data, total_patches * patch_dim) };
        for (img, plan) in images.iter().zip(&plans) {
            let start = plan.row_offset * patch_dim;
            let end = start + plan.rows() * patch_dim;
            kernel::fill_pixel_values(img, plan, cfg, &mut dst[start..end]);
        }

        let merge_unit = cfg.merge_size * cfg.merge_size;
        let grid_thw: Vec<[usize; 3]> = plans.iter().map(|p| p.grid).collect();
        let num_llm_tokens = grid_thw
            .iter()
            .map(|[t, h, w]| t * h * w / merge_unit)
            .collect();

        Ok(FeatureOutput {
            pixel_values,
            grid_thw,
            patch_dim,
            num_llm_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem_mgr::mem_pool::GlobalMemPool;
    use std::collections::HashMap;
    use std::sync::{Mutex, Once};

    static INIT: Once = Once::new();
    /// 全局池单例：串行化本模块测试，避免并发重分配使裸指针失效。
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn init_pool() {
        INIT.call_once(|| f32::init_global(HashMap::new()));
    }

    /// 锁中毒免疫：前序用例失败不影响后续用例拿锁。
    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    #[test]
    fn solid_image_yields_contract_shapes() {
        init_pool();
        let _guard = test_guard();
        let data = vec![128u8; 64 * 64 * 3];
        let img = RgbImage::new(64, 64, &data);
        let extractor = ImageFeatureExtractor::from_config(PreprocessConfig::default());
        let out = extractor.extract(&img).unwrap();

        // 64×64，patch=16 → 每边 4 个 patch，共 16 行；LLM token = 16/4 = 4。
        assert_eq!(out.pixel_values.shape, vec![16, 1536]);
        assert_eq!(out.patch_dim, 1536);
        assert_eq!(out.grid_thw, vec![[1, 4, 4]]);
        assert_eq!(out.num_llm_tokens, vec![4]);
        assert_eq!(out.total_patches(), 16);

        // tensor 数据与 kernel 直算结果逐元素一致。
        let (plans, _) = kernel::plan_batch(&[img], &extractor.config).unwrap();
        let mut expect = vec![0.0f32; 16 * 1536];
        kernel::fill_pixel_values(&img, &plans[0], &extractor.config, &mut expect);
        let got = unsafe { std::slice::from_raw_parts(out.pixel_values.data, 16 * 1536) };
        assert_eq!(got, expect.as_slice());
    }

    #[test]
    fn batch_concatenates_disjoint_row_segments() {
        init_pool();
        let _guard = test_guard();
        let d1 = vec![64u8; 64 * 64 * 3];
        let d2 = vec![200u8; 96 * 64 * 3];
        let imgs = [RgbImage::new(64, 64, &d1), RgbImage::new(96, 64, &d2)];
        let extractor = ImageFeatureExtractor::from_config(PreprocessConfig::default());
        let out = extractor.extract_images(&imgs).unwrap();

        // 64×64 → 4×4 = 16 patches；96×64 → 6×4 = 24 patches
        assert_eq!(out.grid_thw, vec![[1, 4, 4], [1, 4, 6]]);
        assert_eq!(out.total_patches(), 40);
        assert_eq!(out.num_llm_tokens, vec![4, 6]);
        assert_eq!(out.pixel_values.shape, vec![40, 1536]);
    }

    #[test]
    fn from_vision_config_uses_vision_params() {
        let vision = VisionConfig {
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            ..Default::default()
        };
        let extractor = ImageFeatureExtractor::from_vision_config(&vision);
        assert_eq!(extractor.config.patch_dim(), 1536);
        assert_eq!(extractor.config.factor(), 32);
    }

    #[test]
    fn empty_batch_is_err() {
        let extractor = ImageFeatureExtractor::from_config(PreprocessConfig::default());
        assert!(extractor.extract_images(&[]).is_err());
    }
}
