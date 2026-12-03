//! 图像预处理算子：单图 resize + normalize + patchify 的 SPMD 并行版。
//!
//! 静态图纪律：构造期以 ConstPtr/MutPtr 捕获图外侧缓冲（params 块、
//! 平铺 taps 系数表、每线程 scratch、输出行段）；每请求 update 期由
//! 图所有者单线程填表；`run()` 只读表 + 写不相交行段，零分配。
//!
//! 数学真源为 [`crate::feature::kernel::fill_row`]（与 CPU 路径
//! `fill_pixel_values` 共享），patch 行独立 → `assign` 连续区间行划分
//! （HeadLookup 先例）。f32 具体非泛型（FakeEcho 先例）。

use crate::feature::kernel::fill_row;
use crate::operator::assign::assign;
use crate::operator::send_sync_ptr::{ConstPtr, MutPtr};

/// 每请求参数块（图外侧缓冲，repr(C) POD）：update 期单线程写，
/// replay 期只读。`src_ptr` 指向图所有者持有的已解码 RGB 字节。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImagePreprocessParams {
    pub src_ptr: *const u8,
    pub src_w: usize,
    pub src_h: usize,
    pub resized_h: usize,
    pub resized_w: usize,
    /// merge 块行数 = grid_h / merge_size。
    pub hb_count: usize,
    /// merge 块列数 = grid_w / merge_size。
    pub wb_count: usize,
    /// 本图 patch 行数 = grid.prod()。
    pub rows: usize,
}

// 单写者纪律：params 只在 update 期（图外单线程）写入，replay 期全体
// worker 只读，与 FakeEcho 的 sequences_ptr 同款 unsafe Send/Sync 依据。
unsafe impl Send for ImagePreprocessParams {}
unsafe impl Sync for ImagePreprocessParams {}

impl ImagePreprocessParams {
    /// 构造期空参数：src 为空指针、尺寸全 0，由 update 期填充。
    pub fn empty() -> Self {
        Self {
            src_ptr: std::ptr::null(),
            src_w: 0,
            src_h: 0,
            resized_h: 0,
            resized_w: 0,
            hb_count: 0,
            wb_count: 0,
            rows: 0,
        }
    }
}

/// 预处理算子本体：全部缓冲指针构造期捕获，跨请求稳定。
#[derive(Clone)]
pub struct ImagePreprocess {
    params: ConstPtr<ImagePreprocessParams>,
    /// 平铺 x 轴系数表（每输出列连续 4 项），容量 max_grid_side*p*4。
    x_idx: ConstPtr<usize>,
    x_w: ConstPtr<f32>,
    /// 平铺 y 轴系数表（每输出行连续 4 项）。
    y_idx: ConstPtr<usize>,
    y_w: ConstPtr<f32>,
    /// 每线程水平 pass scratch：`[thread_num, 4*p]`，run 取本线程段。
    hbuf: MutPtr<f32>,
    /// pixel_values 输出基址（容量 max_patches_per_image * patch_dim）。
    output: MutPtr<f32>,
    affine_a: [f32; 3],
    affine_b: [f32; 3],
    p: usize,
    m: usize,
    t: usize,
    patch_dim: usize,
}

impl ImagePreprocess {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        params: *const ImagePreprocessParams,
        x_idx: *const usize,
        x_w: *const f32,
        y_idx: *const usize,
        y_w: *const f32,
        hbuf: *mut f32,
        output: *mut f32,
        affine_a: [f32; 3],
        affine_b: [f32; 3],
        p: usize,
        m: usize,
        t: usize,
        patch_dim: usize,
    ) -> Self {
        Self {
            params: ConstPtr { ptr: params },
            x_idx: ConstPtr { ptr: x_idx },
            x_w: ConstPtr { ptr: x_w },
            y_idx: ConstPtr { ptr: y_idx },
            y_w: ConstPtr { ptr: y_w },
            hbuf: MutPtr { ptr: hbuf },
            output: MutPtr { ptr: output },
            affine_a,
            affine_b,
            p,
            m,
            t,
            patch_dim,
        }
    }

    /// SPMD 入口：`total_size` = 本图 patch 行数，行划分后逐行调
    /// 零分配行核。行序与 kernel::fill_pixel_values 同契约：
    /// grid_t → hb → wb → mh → mw（mw 最快）。
    pub fn run(&self, total_size: usize, cpu_num: usize, thread_id: usize) {
        let Some((begin, end)) = assign(total_size, cpu_num, thread_id) else {
            return;
        };

        let p = self.p;
        let m = self.m;
        let t = self.t;
        let patch_dim = self.patch_dim;

        unsafe {
            let prm = &*self.params.ptr;
            debug_assert_eq!(prm.rows, total_size);
            let src = std::slice::from_raw_parts(prm.src_ptr, prm.src_w * prm.src_h * 3);
            let x_len = prm.resized_w * 4;
            let y_len = prm.resized_h * 4;
            let x_idx = std::slice::from_raw_parts(self.x_idx.ptr, x_len);
            let x_w = std::slice::from_raw_parts(self.x_w.ptr, x_len);
            let y_idx = std::slice::from_raw_parts(self.y_idx.ptr, y_len);
            let y_w = std::slice::from_raw_parts(self.y_w.ptr, y_len);
            // 本线程 scratch 段：各线程 disjoint，无共享写。
            let hbuf = std::slice::from_raw_parts_mut(self.hbuf.ptr.add(thread_id * 4 * p), 4 * p);

            for r in begin..end {
                let mw = r % m;
                let mh = (r / m) % m;
                let wb = (r / (m * m)) % prm.wb_count;
                let hb = (r / (m * m * prm.wb_count)) % prm.hb_count;
                let y0 = (hb * m + mh) * p;
                let x0 = (wb * m + mw) * p;
                let dst_row =
                    std::slice::from_raw_parts_mut(self.output.ptr.add(r * patch_dim), patch_dim);
                fill_row(
                    src,
                    prm.src_w,
                    x_idx,
                    x_w,
                    y_idx,
                    y_w,
                    y0,
                    x0,
                    &self.affine_a,
                    &self.affine_b,
                    p,
                    t,
                    patch_dim,
                    hbuf,
                    dst_row,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feature::kernel::{build_taps, fill_pixel_values, flatten_taps, plan_batch};
    use crate::feature::{PreprocessConfig, RgbImage};
    use rand::RngExt;

    /// 测试夹具：侧缓冲全部持有所有权且不移动，算子指针跨 run 稳定。
    struct Fixture {
        #[allow(dead_code)]
        params: Box<ImagePreprocessParams>,
        #[allow(dead_code)]
        taps: (Vec<usize>, Vec<f32>, Vec<usize>, Vec<f32>),
        #[allow(dead_code)]
        hbuf: Vec<f32>,
        out: Vec<f32>,
        op: ImagePreprocess,
        rows: usize,
        patch_dim: usize,
    }

    fn fixture(
        data: &[u8],
        w: usize,
        h: usize,
        cfg: &PreprocessConfig,
        thread_num: usize,
    ) -> Fixture {
        let img = RgbImage::new(w, h, data);
        let (plans, total) = plan_batch(&[img], cfg).unwrap();
        let plan = &plans[0];
        let p = cfg.patch_size;
        let m = cfg.merge_size;
        let t = cfg.temporal_patch_size;
        let patch_dim = cfg.patch_dim();

        let (x_idx, x_w) = flatten_taps(&build_taps(w, plan.resized_w));
        let (y_idx, y_w) = flatten_taps(&build_taps(h, plan.resized_h));

        let mut params = Box::new(ImagePreprocessParams {
            src_ptr: data.as_ptr(),
            src_w: w,
            src_h: h,
            resized_h: plan.resized_h,
            resized_w: plan.resized_w,
            hb_count: plan.grid[1] / m,
            wb_count: plan.grid[2] / m,
            rows: total,
        });
        let mut hbuf = vec![0.0f32; thread_num * 4 * p];
        let mut out = vec![0.0f32; total * patch_dim];

        let mut affine_a = [0.0f32; 3];
        let mut affine_b = [0.0f32; 3];
        for c in 0..3 {
            affine_a[c] = cfg.rescale_factor / cfg.image_std[c];
            affine_b[c] = -cfg.image_mean[c] / cfg.image_std[c];
        }

        let op = ImagePreprocess::new(
            &mut *params,
            x_idx.as_ptr(),
            x_w.as_ptr(),
            y_idx.as_ptr(),
            y_w.as_ptr(),
            hbuf.as_mut_ptr(),
            out.as_mut_ptr(),
            affine_a,
            affine_b,
            p,
            m,
            t,
            patch_dim,
        );
        Fixture {
            params,
            taps: (x_idx, x_w, y_idx, y_w),
            hbuf,
            out,
            op,
            rows: total,
            patch_dim,
        }
    }

    fn random_image(w: usize, h: usize) -> Vec<u8> {
        let mut rng = rand::rng();
        (0..w * h * 3)
            .map(|_| rng.random_range(0..=255u8))
            .collect()
    }

    /// CPU 路径参考：fill_pixel_values 直算（数学真源相同，但走
    /// 独立行序分解代码路径）。
    fn reference(data: &[u8], w: usize, h: usize, cfg: &PreprocessConfig) -> Vec<f32> {
        let img = RgbImage::new(w, h, data);
        let (plans, total) = plan_batch(&[img], cfg).unwrap();
        let mut expect = vec![0.0f32; total * cfg.patch_dim()];
        fill_pixel_values(&img, &plans[0], cfg, &mut expect);
        expect
    }

    #[test]
    fn matches_fill_pixel_values_bitwise() {
        let cfg = PreprocessConfig::default();
        for (w, h) in [(100, 70), (64, 64), (37, 53), (96, 64)] {
            let data = random_image(w, h);
            let f = fixture(&data, w, h, &cfg, 1);
            f.op.run(f.rows, 1, 0);
            assert_eq!(f.out, reference(&data, w, h, &cfg), "size {w}x{h}");
        }
        // 预算夹取（缩小）路径
        let small = PreprocessConfig {
            max_pixels: Some(32 * 32 * 16),
            ..Default::default()
        };
        let data = random_image(300, 300);
        let f = fixture(&data, 300, 300, &small, 1);
        f.op.run(f.rows, 1, 0);
        assert_eq!(f.out, reference(&data, 300, 300, &small));
    }

    #[test]
    fn multi_thread_sequential_runs_equal_single_thread() {
        let cfg = PreprocessConfig::default();
        let data = random_image(100, 70);
        let expect = reference(&data, 100, 70, &cfg);
        // 线程数含非整除（3）、超行数（32 > 24 行）两种边界。
        for thread_num in [2usize, 3, 4, 32] {
            let f = fixture(&data, 100, 70, &cfg, thread_num);
            for tid in 0..thread_num {
                f.op.run(f.rows, thread_num, tid);
            }
            assert_eq!(f.out, expect, "thread_num {thread_num}");
        }
    }

    #[test]
    fn equal_value_frames_are_bitwise_identical() {
        let cfg = PreprocessConfig::default();
        let data = random_image(64, 64);
        let f = fixture(&data, 64, 64, &cfg, 2);
        for tid in 0..2 {
            f.op.run(f.rows, 2, tid);
        }
        let p = cfg.patch_size;
        let t = cfg.temporal_patch_size;
        let block = p * p;
        for r in 0..f.rows {
            for c in 0..3 {
                let t0 = r * f.patch_dim + c * t * block;
                for ti in 1..t {
                    let tt = r * f.patch_dim + (c * t + ti) * block;
                    assert_eq!(&f.out[t0..t0 + block], &f.out[tt..tt + block]);
                }
            }
        }
    }
}
