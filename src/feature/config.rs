//! 预处理配置：对应 `preprocessor_config.json`（或嵌套 `processor_config.json`
//! 的 `image_processor` 子对象），缺省回退 Qwen2VL/qwen3_5 默认值。
//!
//! qwen3_5 的预处理恒为 resize → rescale → normalize 全开，故本模块不支持
//! `do_*` 开关关闭：配置显式给 `false` 时直接报错，而非静默跳过。

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// HF `IMAGE_PROCESSOR_NAME`。
const IMAGE_PROCESSOR_NAME: &str = "preprocessor_config.json";
/// HF `PROCESSOR_NAME`（嵌套 processor 配置）。
const PROCESSOR_NAME: &str = "processor_config.json";

/// `size` 字段：新版 Qwen2VL 配置用 `shortest_edge`/`longest_edge` 表达
/// min_pixels/max_pixels；旧版直接给顶层 `min_pixels`/`max_pixels`。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SizeDict {
    #[serde(default)]
    pub shortest_edge: Option<usize>,
    #[serde(default)]
    pub longest_edge: Option<usize>,
}

/// 预处理配置。结构级 `#[serde(default)]`：缺键自动落到 `Default`
/// （即 Qwen2VL/qwen3_5 默认），沿用 `config::vision_config` 惯例。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PreprocessConfig {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub image_mean: Vec<f32>,
    pub image_std: Vec<f32>,
    pub rescale_factor: f32,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub size: Option<SizeDict>,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            // CLIP / Qwen-VL 标准均值与方差。
            image_mean: vec![0.48145466, 0.4578275, 0.40821073],
            image_std: vec![0.26862954, 0.26130258, 0.27577711],
            rescale_factor: 1.0 / 255.0,
            min_pixels: None,
            max_pixels: None,
            size: None,
        }
    }
}

impl PreprocessConfig {
    /// 由视觉编码器超参构造（patch/merge/temporal 来自 `VisionConfig`），
    /// 其余用 Qwen2VL 默认。用于没有 `preprocessor_config.json` 时的便捷路径。
    pub fn from_vision_params(
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
    ) -> Self {
        Self {
            patch_size,
            merge_size,
            temporal_patch_size,
            ..Default::default()
        }
    }

    /// 生效的 min_pixels：优先 `size.shortest_edge`，其次顶层 `min_pixels`，
    /// 最后默认 56×56。
    pub fn effective_min_pixels(&self) -> usize {
        self.size
            .as_ref()
            .and_then(|s| s.shortest_edge)
            .or(self.min_pixels)
            .unwrap_or(56 * 56)
    }

    /// 生效的 max_pixels：优先 `size.longest_edge`，其次顶层 `max_pixels`，
    /// 最后默认 28×28×1280。
    pub fn effective_max_pixels(&self) -> usize {
        self.size
            .as_ref()
            .and_then(|s| s.longest_edge)
            .or(self.max_pixels)
            .unwrap_or(28 * 28 * 1280)
    }

    /// `smart_resize` 的对齐因子 = patch_size * merge_size。
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// 每个 patch 的特征维度 = C * temporal_patch_size * patch_size²。
    pub fn patch_dim(&self) -> usize {
        3 * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// 单图 patch 行数上界：smart_resize 的 max 分支 floor 保证
    /// `resized_h * resized_w <= max_pixels`。min_pixels 的 ceil 分支在
    /// min≈max 的病态配置下可能越界，由调用方容量断言兜底报错。
    pub fn max_patches_per_image(&self) -> usize {
        self.effective_max_pixels() / (self.patch_size * self.patch_size)
    }

    /// 全分辨率网格长边（patch 单位）上界：短边 >= factor，故
    /// 长边像素 <= max_pixels / factor。全景图长边可远超 sqrt(max_pixels)，
    /// 不能用平方根估界。+1 作安全余量。
    pub fn max_grid_side(&self) -> usize {
        self.effective_max_pixels() / (self.patch_size * self.factor()) + 1
    }

    /// 从模型目录加载：优先嵌套 `processor_config.json` 的 `image_processor`
    /// 子对象，其次 `preprocessor_config.json`（对齐 HF 优先级）。
    pub fn load_from_dir(dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let dir = dir.as_ref();
        let processor_path = dir.join(PROCESSOR_NAME);
        if processor_path.exists() {
            let raw = std::fs::read_to_string(&processor_path)
                .map_err(|e| anyhow::anyhow!("unable to read {}: {e}", processor_path.display()))?;
            let value: Value = serde_json::from_str(&raw).map_err(|e| {
                anyhow::anyhow!("unable to parse {}: {e}", processor_path.display())
            })?;
            if let Some(sub) = value.get("image_processor") {
                check_do_flags(sub, &processor_path)?;
                return serde_json::from_value(sub.clone()).map_err(|e| {
                    anyhow::anyhow!(
                        "unable to deserialize image_processor in {}: {e}",
                        processor_path.display()
                    )
                });
            }
        }

        let image_path = dir.join(IMAGE_PROCESSOR_NAME);
        if image_path.exists() {
            let raw = std::fs::read_to_string(&image_path)
                .map_err(|e| anyhow::anyhow!("unable to read {}: {e}", image_path.display()))?;
            let value: Value = serde_json::from_str(&raw)
                .map_err(|e| anyhow::anyhow!("unable to parse {}: {e}", image_path.display()))?;
            check_do_flags(&value, &image_path)?;
            return serde_json::from_value(value).map_err(|e| {
                anyhow::anyhow!("unable to deserialize {}: {e}", image_path.display())
            });
        }

        anyhow::bail!(
            "no image processor config found in {} (expected {PROCESSOR_NAME} or {IMAGE_PROCESSOR_NAME})",
            dir.display()
        )
    }
}

/// 固定流水线守卫：qwen3_5 预处理恒全开，显式关闭任一环节即报错。
fn check_do_flags(value: &Value, path: &Path) -> anyhow::Result<()> {
    for flag in ["do_resize", "do_rescale", "do_normalize"] {
        if value.get(flag) == Some(&Value::Bool(false)) {
            anyhow::bail!(
                "{flag}=false in {} is unsupported: qwen3_5 preprocessing is always fully enabled",
                path.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_keys_fall_back_to_defaults() {
        let cfg: PreprocessConfig = serde_json::from_str(r#"{"patch_size": 14}"#).unwrap();
        assert_eq!(cfg.patch_size, 14);
        assert_eq!(cfg.merge_size, 2);
        assert_eq!(cfg.temporal_patch_size, 2);
        assert_eq!(cfg.factor(), 28);
        assert_eq!(cfg.patch_dim(), 3 * 2 * 14 * 14);
        assert_eq!(cfg.effective_min_pixels(), 56 * 56);
        assert_eq!(cfg.effective_max_pixels(), 28 * 28 * 1280);
    }

    #[test]
    fn size_dict_takes_priority_over_top_level() {
        let cfg: PreprocessConfig = serde_json::from_str(
            r#"{"min_pixels": 100, "max_pixels": 200,
                "size": {"shortest_edge": 3136, "longest_edge": 1003520}}"#,
        )
        .unwrap();
        assert_eq!(cfg.effective_min_pixels(), 3136);
        assert_eq!(cfg.effective_max_pixels(), 1003520);
    }

    #[test]
    fn nested_processor_config_wins_and_do_flags_rejected() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            r#"{"patch_size": 14}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("processor_config.json"),
            r#"{"image_processor": {"patch_size": 16, "merge_size": 2}}"#,
        )
        .unwrap();
        let cfg = PreprocessConfig::load_from_dir(dir.path()).unwrap();
        assert_eq!(cfg.patch_size, 16);

        std::fs::write(
            dir.path().join("processor_config.json"),
            r#"{"image_processor": {"do_normalize": false}}"#,
        )
        .unwrap();
        assert!(PreprocessConfig::load_from_dir(dir.path()).is_err());
    }

    #[test]
    fn capacity_bounds_derive_from_max_pixels() {
        use crate::feature::kernel::smart_resize;
        let cfg = PreprocessConfig::default();
        // 默认 max_pixels = 28*28*1280 = 1003520，patch=16，factor=32。
        assert_eq!(cfg.max_patches_per_image(), 1003520 / 256); // 3920
        assert_eq!(cfg.max_grid_side(), 1003520 / (16 * 32) + 1); // 1961

        // 小预算配置：64×64 → 每图至多 16 patch，长边网格上界 9。
        let small = PreprocessConfig {
            max_pixels: Some(64 * 64),
            ..Default::default()
        };
        assert_eq!(small.max_patches_per_image(), 16);
        assert_eq!(small.max_grid_side(), 4096 / 512 + 1); // 9

        // 上界确实包住 smart_resize 结果（含全景图长边路径）。
        for (h, w) in [(64, 64), (2000, 2000), (32, 100000), (100, 70)] {
            if let Ok((rh, rw)) = smart_resize(
                h,
                w,
                small.factor(),
                small.effective_min_pixels(),
                small.effective_max_pixels(),
            ) {
                assert!((rh / 16) * (rw / 16) <= small.max_patches_per_image());
                assert!((rh / 16).max(rw / 16) <= small.max_grid_side());
            }
        }
    }

    #[test]
    fn missing_config_is_err() {
        let dir = tempfile::tempdir().unwrap();
        assert!(PreprocessConfig::load_from_dir(dir.path()).is_err());
    }
}
