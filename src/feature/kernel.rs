//! 融合预处理数学：smart_resize 规划 + resize/normalize/patchify 三合一内核。
//!
//! 输出契约（由 `scripts/qwen3_5/modeling_qwen3_5.py` 的
//! `Qwen3_5VisionPatchEmbed.forward` 里 `view(-1, C, T, P, P)` 反推）：
//! - `pixel_values`：`[total_patches, C*T*P*P]`，每行按 `[C,T,Ph,Pw]` 行主序展平；
//! - `grid_thw`：单位为 patch（`grid_h = resized_h / patch_size`）；
//! - patch 行序：`grid_t → (grid_h/merge) → (grid_w/merge) → merge_h → merge_w`。
//!
//! 融合要点：
//! - 逐输出行可分离双三次：每个输出行只物化其 4 个 y-tap 源行的水平
//!   插值（`4*P` scratch，与源图尺寸无关），无全图中间 f32；系数表每图
//!   预计算一次，全图共享查表。行核 `fill_row` 零分配，供 CPU 路径与
//!   `operator::image_preprocess::ImagePreprocess` 算子共享。
//! - 仿射后置：双三次线性且 Keys 核权重和为 1，rescale/normalize 与之可交换，
//!   每个输出元素只做一次 `a[c]*x + b[c]`。
//! - t=2 等值帧块复制：单图为视频兼容复制出的两帧逐位相同
//!   （Conv3d 时间核一次消费 2 帧，图视共用编码器），t≥1 块直接 memcpy。

use crate::feature::config::PreprocessConfig;
use crate::feature::image::RgbImage;

/// `smart_resize` 允许的最大长宽比（HF `MAX_RATIO`）。
const MAX_RATIO: f64 = 200.0;

/// Python `round()`（四舍六入五成双，round-half-to-even）。
fn py_round(x: f64) -> i64 {
    let f = x.floor();
    let diff = x - f;
    let fi = f as i64;
    if diff > 0.5 {
        fi + 1
    } else if diff < 0.5 {
        fi
    } else if fi % 2 == 0 {
        fi
    } else {
        fi + 1
    }
}

/// HF `smart_resize`：把 (height, width) 对齐到 `factor` 的整数倍，并夹到
/// `[min_pixels, max_pixels]` 像素预算内（保持长宽比）。
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> anyhow::Result<(usize, usize)> {
    if factor == 0 {
        anyhow::bail!("smart_resize factor must be > 0");
    }
    let h = height as f64;
    let w = width as f64;
    if h <= 0.0 || w <= 0.0 {
        anyhow::bail!("smart_resize got non-positive dimension: {height}x{width}");
    }
    let ratio = h.max(w) / h.min(w);
    if ratio > MAX_RATIO {
        anyhow::bail!("absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}");
    }

    let f = factor as f64;
    let mut h_bar = (py_round(h / f) as f64 * f).max(f) as usize;
    let mut w_bar = (py_round(w / f) as f64 * f).max(f) as usize;

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = (((h / beta / f).floor()) as usize * factor).max(factor);
        w_bar = (((w / beta / f).floor()) as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil()) as usize * factor;
        w_bar = ((w * beta / f).ceil()) as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// 单图预处理规划：目标尺寸、patch 网格与在整批 tensor 中的行偏移。
#[derive(Debug, Clone)]
pub struct ImagePlan {
    pub resized_h: usize,
    pub resized_w: usize,
    /// `[grid_t, grid_h, grid_w]`，patch 单位；单图恒 `grid_t = 1`。
    pub grid: [usize; 3],
    /// 本图首行在整批 `[total_patches, patch_dim]` 中的行号。
    pub row_offset: usize,
}

impl ImagePlan {
    /// 本图 patch 行数。
    pub fn rows(&self) -> usize {
        self.grid[0] * self.grid[1] * self.grid[2]
    }
}

/// 批量静态规划：先对全批跑 smart_resize，得到各图网格与不相交行偏移，
/// 供门面一次性预分配整批 tensor（契合静态图"提前分配"哲学）。
pub fn plan_batch(
    images: &[RgbImage],
    cfg: &PreprocessConfig,
) -> anyhow::Result<(Vec<ImagePlan>, usize)> {
    let p = cfg.patch_size;
    let m = cfg.merge_size;
    let t = cfg.temporal_patch_size;
    if p == 0 || m == 0 || t == 0 {
        anyhow::bail!("patch_size/merge_size/temporal_patch_size must be > 0");
    }

    let mut plans = Vec::with_capacity(images.len());
    let mut total = 0usize;
    for img in images {
        if img.data.len() != img.width * img.height * 3 {
            anyhow::bail!(
                "RGB buffer length {} != width*height*3 ({}*{}*3)",
                img.data.len(),
                img.width,
                img.height
            );
        }
        let (rh, rw) = smart_resize(
            img.height,
            img.width,
            cfg.factor(),
            cfg.effective_min_pixels(),
            cfg.effective_max_pixels(),
        )?;
        if rh % p != 0 || rw % p != 0 || (rh / p) % m != 0 || (rw / p) % m != 0 {
            anyhow::bail!("resized {rh}x{rw} not divisible by patch_size*merge_size ({p}*{m})");
        }
        let grid = [1, rh / p, rw / p];
        plans.push(ImagePlan {
            resized_h: rh,
            resized_w: rw,
            grid,
            row_offset: total,
        });
        total += grid[0] * grid[1] * grid[2];
    }
    Ok((plans, total))
}

/// Keys 双三次核（a = -0.75，匹配 torchvision/PIL BICUBIC）。
fn cubic_weight(x: f32) -> f32 {
    const A: f32 = -0.75;
    let ax = x.abs();
    if ax <= 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((A * ax - 5.0 * A) * ax + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

/// 系数表：每个目标坐标的 4 个 (源索引, 权重)，索引已边界钳制。
/// 每图每轴只算一次，全图所有通道与 patch 共享查表。
pub(crate) fn build_taps(src_len: usize, dst_len: usize) -> Vec<[(usize, f32); 4]> {
    let scale = src_len as f32 / dst_len as f32;
    let last = src_len as i64 - 1;
    (0..dst_len)
        .map(|i| {
            let coord = (i as f32 + 0.5) * scale - 0.5;
            let x0 = coord.floor() as i64;
            let mut taps = [(0usize, 0.0f32); 4];
            for k in 0..4 {
                let tap = x0 - 1 + k as i64;
                let w = cubic_weight(coord - tap as f32);
                taps[k] = (tap.clamp(0, last.max(0)) as usize, w);
            }
            taps
        })
        .collect()
}

/// 把 build_taps 的 (索引, 权重) 对表平铺为 idx/w 两条数组（每目标坐标
/// 连续 4 项），供图外侧缓冲以 `ConstPtr<usize>`/`ConstPtr<f32>` 捕获。
pub(crate) fn flatten_taps(taps: &[[(usize, f32); 4]]) -> (Vec<usize>, Vec<f32>) {
    let mut idx = Vec::with_capacity(taps.len() * 4);
    let mut w = Vec::with_capacity(taps.len() * 4);
    for tap in taps {
        for &(i, weight) in tap {
            idx.push(i);
            w.push(weight);
        }
    }
    (idx, w)
}

/// 融合内核：把单图 resize + normalize + patchify 的结果直写 `dst`
/// （本图行段，长度 = `plan.rows() * cfg.patch_dim()`）。
///
/// 逐 patch 行调用零分配行核 [`fill_row`]；行序与坐标分解在此完成。
pub fn fill_pixel_values(
    img: &RgbImage,
    plan: &ImagePlan,
    cfg: &PreprocessConfig,
    dst: &mut [f32],
) {
    let p = cfg.patch_size;
    let m = cfg.merge_size;
    let t = cfg.temporal_patch_size;
    let patch_dim = cfg.patch_dim();
    let rows = plan.rows();
    assert_eq!(
        dst.len(),
        rows * patch_dim,
        "fill_pixel_values dst length mismatch: {} != {rows}*{patch_dim}",
        dst.len()
    );

    let (x_idx, x_w) = flatten_taps(&build_taps(img.width, plan.resized_w));
    let (y_idx, y_w) = flatten_taps(&build_taps(img.height, plan.resized_h));

    // 仿射后置：out = px * (rescale/std) + (-mean/std)。
    let mut affine_a = [0.0f32; 3];
    let mut affine_b = [0.0f32; 3];
    for c in 0..3 {
        affine_a[c] = cfg.rescale_factor / cfg.image_std[c];
        affine_b[c] = -cfg.image_mean[c] / cfg.image_std[c];
    }

    let mut hbuf = vec![0.0f32; 4 * p];
    let hb_count = plan.grid[1] / m;
    let wb_count = plan.grid[2] / m;

    for r in 0..rows {
        // 行序：grid_t → hb → wb → mh → mw（mw 最快）
        let mw = r % m;
        let mh = (r / m) % m;
        let wb = (r / (m * m)) % wb_count;
        let hb = (r / (m * m * wb_count)) % hb_count;
        let y0 = (hb * m + mh) * p;
        let x0 = (wb * m + mw) * p;
        fill_row(
            img.data,
            img.width,
            &x_idx,
            &x_w,
            &y_idx,
            &y_w,
            y0,
            x0,
            &affine_a,
            &affine_b,
            p,
            t,
            patch_dim,
            &mut hbuf,
            &mut dst[r * patch_dim..(r + 1) * patch_dim],
        );
    }
}

/// 单 patch 行融合行核（零分配，CPU 路径与 ImagePreprocess 算子共享的
/// 数学真源）：把输出行 `(y0, x0)` 起的 `p×p` patch 写入 `dst_row`。
///
/// 逐输出行策略：每个输出行 ph 只物化其 4 个 y-tap 源行的水平插值
/// （`hbuf[4*p]`，与源图尺寸无关），再垂直 4-tap 点积 + 仿射；
/// 逐元素运算顺序与可分离双三次定义一致。t≥1 等值帧按通道块复制。
///
/// `x_idx`/`x_w`、`y_idx`/`y_w` 为平铺的全分辨率系数表（flatten_taps
/// 产物，每目标坐标连续 4 项）；`hbuf` 长度须 >= `4*p`；`dst_row` 长度
/// 须为 `patch_dim = 3*t*p*p`。
pub fn fill_row(
    src: &[u8],
    src_w: usize,
    x_idx: &[usize],
    x_w: &[f32],
    y_idx: &[usize],
    y_w: &[f32],
    y0: usize,
    x0: usize,
    affine_a: &[f32; 3],
    affine_b: &[f32; 3],
    p: usize,
    t: usize,
    patch_dim: usize,
    hbuf: &mut [f32],
    dst_row: &mut [f32],
) {
    debug_assert!(hbuf.len() >= 4 * p);
    debug_assert_eq!(dst_row.len(), patch_dim);
    debug_assert!(x_idx.len() >= (x0 + p) * 4 && x_w.len() >= (x0 + p) * 4);
    debug_assert!(y_idx.len() >= (y0 + p) * 4 && y_w.len() >= (y0 + p) * 4);
    let block = p * p;

    for c in 0..3 {
        let t0_off = c * t * block;
        for ph in 0..p {
            let yt = (y0 + ph) * 4;
            // 水平 pass：本输出行的 4 个 tap 源行 × p 个输出列。
            for k in 0..4 {
                let src_row = y_idx[yt + k] * src_w * 3 + c;
                for j in 0..p {
                    let xt = (x0 + j) * 4;
                    let mut acc = 0.0f32;
                    for k2 in 0..4 {
                        acc += src[src_row + x_idx[xt + k2] * 3] as f32 * x_w[xt + k2];
                    }
                    hbuf[k * p + j] = acc;
                }
            }
            // 垂直 pass + 仿射，写 [C, T=0, Ph, Pw] 块。
            for pw in 0..p {
                let mut acc = 0.0f32;
                for k in 0..4 {
                    acc += hbuf[k * p + pw] * y_w[yt + k];
                }
                dst_row[t0_off + ph * p + pw] = affine_a[c] * acc + affine_b[c];
            }
        }
        // t≥1 等值帧：按通道块复制。
        for ti in 1..t {
            let src_off = t0_off;
            let dst_off = (c * t + ti) * block;
            dst_row.copy_within(src_off..src_off + block, dst_off);
        }
    }
}

/// 朴素参考实现（仅测试）：逐像素 16-tap 2D 双三次 + 逐元素归一化 +
/// 直白 patchify。与融合内核走完全独立的代码路径，做数值等价门禁。
#[cfg(test)]
pub(crate) mod reference {
    use super::*;

    fn sample(src: &[u8], w: usize, h: usize, c: usize, y: i64, x: i64) -> f32 {
        let yy = y.clamp(0, h as i64 - 1) as usize;
        let xx = x.clamp(0, w as i64 - 1) as usize;
        src[(yy * w + xx) * 3 + c] as f32
    }

    pub fn preprocess(img: &RgbImage, cfg: &PreprocessConfig, rh: usize, rw: usize) -> Vec<f32> {
        let p = cfg.patch_size;
        let m = cfg.merge_size;
        let t = cfg.temporal_patch_size;
        let (sw, sh) = (img.width, img.height);
        let xs = sw as f32 / rw as f32;
        let ys = sh as f32 / rh as f32;

        // 全图 CHW 双三次（逐像素 4×4 直接采样）+ 归一化。
        let mut resized = vec![0.0f32; 3 * rh * rw];
        for c in 0..3 {
            for y in 0..rh {
                let cy = (y as f32 + 0.5) * ys - 0.5;
                let y0 = cy.floor() as i64;
                for x in 0..rw {
                    let cx = (x as f32 + 0.5) * xs - 0.5;
                    let x0 = cx.floor() as i64;
                    let mut acc = 0.0f32;
                    for ky in 0..4 {
                        let wy = cubic_weight(cy - (y0 - 1 + ky) as f32);
                        for kx in 0..4 {
                            let wx = cubic_weight(cx - (x0 - 1 + kx) as f32);
                            acc += sample(img.data, sw, sh, c, y0 - 1 + ky, x0 - 1 + kx) * wy * wx;
                        }
                    }
                    let v = acc * cfg.rescale_factor;
                    resized[c * rh * rw + y * rw + x] = (v - cfg.image_mean[c]) / cfg.image_std[c];
                }
            }
        }

        // 直白 patchify：t 帧等值，行序与融合内核同契约。
        let gh = rh / p;
        let gw = rw / p;
        let hb_count = gh / m;
        let wb_count = gw / m;
        let patch_dim = 3 * t * p * p;
        let rows = gh * gw;
        let mut out = vec![0.0f32; rows * patch_dim];
        for r in 0..rows {
            let mw = r % m;
            let mh = (r / m) % m;
            let wb = (r / (m * m)) % wb_count;
            let hb = (r / (m * m * wb_count)) % hb_count;
            let y0 = (hb * m + mh) * p;
            let x0 = (wb * m + mw) * p;
            for c in 0..3 {
                for ti in 0..t {
                    for ph in 0..p {
                        for pw in 0..p {
                            let v = resized[c * rh * rw + (y0 + ph) * rw + (x0 + pw)];
                            out[r * patch_dim + ((c * t + ti) * p + ph) * p + pw] = v;
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::RngExt;

    fn random_image(w: usize, h: usize) -> Vec<u8> {
        let mut rng = rand::rng();
        (0..w * h * 3)
            .map(|_| rng.random_range(0..=255u8))
            .collect()
    }

    #[test]
    fn smart_resize_aligns_clamps_and_rejects_ratio() {
        // factor = 16*2 = 32，预算内对齐
        let (h, w) = smart_resize(100, 200, 32, 56 * 56, 28 * 28 * 1280).unwrap();
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!((h as i64 - 96).abs() <= 32);
        assert!((w as i64 - 192).abs() <= 32);

        // 超预算缩小
        let (h2, w2) = smart_resize(2000, 2000, 32, 56 * 56, 32 * 32 * 16).unwrap();
        assert!(h2 * w2 <= 32 * 32 * 16 + 32 * 32);
        assert_eq!(h2 % 32, 0);

        // 欠预算放大
        let (h3, w3) = smart_resize(10, 10, 32, 56 * 56, 28 * 28 * 1280).unwrap();
        assert!(h3 * w3 >= 56 * 56);
        assert_eq!(h3 % 32, 0);
        assert_eq!(w3 % 32, 0);

        // 长宽比过大报错
        assert!(smart_resize(10, 100000, 32, 56 * 56, 28 * 28 * 1280).is_err());
    }

    #[test]
    fn golden_shape_blog_example() {
        // 博客 4.1 实例：2048×1365 → 2048×1376，grid [1,86,128]，
        // 11008 patches，2752 LLM tokens（预算放宽到 4096² 以容纳该图）。
        let cfg = PreprocessConfig {
            max_pixels: Some(4096 * 4096),
            ..Default::default()
        };
        let data = vec![0u8; 2048 * 1365 * 3];
        let img = RgbImage::new(2048, 1365, &data);
        let (plans, total) = plan_batch(&[img], &cfg).unwrap();
        assert_eq!((plans[0].resized_h, plans[0].resized_w), (1376, 2048));
        assert_eq!(plans[0].grid, [1, 86, 128]);
        assert_eq!(total, 11008);
        assert_eq!(total / (cfg.merge_size * cfg.merge_size), 2752);
    }

    fn check_fused_against_reference(w: usize, h: usize, cfg: &PreprocessConfig) {
        let data = random_image(w, h);
        let img = RgbImage::new(w, h, &data);
        let (plans, total) = plan_batch(&[img], cfg).unwrap();
        let patch_dim = cfg.patch_dim();
        let mut dst = vec![0.0f32; total * patch_dim];
        fill_pixel_values(&img, &plans[0], cfg, &mut dst);

        let expect = reference::preprocess(&img, cfg, plans[0].resized_h, plans[0].resized_w);
        assert_eq!(dst.len(), expect.len());
        for (&a, &b) in dst.iter().zip(expect.iter()) {
            assert_relative_eq!(a, b, epsilon = 1e-4, max_relative = 1e-4);
        }

        // t≥1 块与 t=0 块逐位相等（等值帧契约）。
        let p = cfg.patch_size;
        let t = cfg.temporal_patch_size;
        let block = p * p;
        for r in 0..total {
            for c in 0..3 {
                let t0 = r * patch_dim + c * t * block;
                for ti in 1..t {
                    let tt = r * patch_dim + (c * t + ti) * block;
                    assert_eq!(&dst[t0..t0 + block], &dst[tt..tt + block]);
                }
            }
        }
    }

    #[test]
    fn fused_matches_reference_on_random_images() {
        let cfg = PreprocessConfig::default();
        // 非整除尺寸、恒等尺寸、欠预算放大路径
        for (w, h) in [(100, 70), (64, 64), (37, 53), (96, 64)] {
            check_fused_against_reference(w, h, &cfg);
        }
        // 触发预算夹取（缩小）路径
        let small_budget = PreprocessConfig {
            max_pixels: Some(32 * 32 * 16),
            ..Default::default()
        };
        check_fused_against_reference(300, 300, &small_budget);
    }

    #[test]
    fn plan_batch_offsets_are_disjoint() {
        let cfg = PreprocessConfig::default();
        let d1 = vec![0u8; 64 * 64 * 3];
        let d2 = vec![0u8; 96 * 64 * 3];
        let imgs = [RgbImage::new(64, 64, &d1), RgbImage::new(96, 64, &d2)];
        let (plans, total) = plan_batch(&imgs, &cfg).unwrap();
        assert_eq!(plans[0].row_offset, 0);
        assert_eq!(plans[1].row_offset, plans[0].rows());
        assert_eq!(total, plans[0].rows() + plans[1].rows());
    }

    #[test]
    fn bad_buffer_length_is_err() {
        let cfg = PreprocessConfig::default();
        let data = vec![0u8; 10];
        let img = RgbImage::new(64, 64, &data);
        assert!(plan_batch(&[img], &cfg).is_err());
    }
}
