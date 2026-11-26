//! VNNI2 GEMM dispatch and AMX-FP16 tile kernel with FP32 accumulation.

use std::arch::x86_64::{
    _tile_dpfp16ps, _tile_loadconfig, _tile_loadd, _tile_release, _tile_stored, _tile_zero,
};
use std::f16;

use super::tile::{request_amx_permission, TileConfig};
use crate::kernel::x86_64::f16_512::matmul_vnni2::packed_gemm_simd;

pub fn available() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
}

/// Multiplies row-major A by B packed as adjacent FP16 pairs along K.
/// Writes a contiguous row-major output with FP32 accumulation.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn packed_gemm<const ADD: bool>(
    rows: usize,
    cols: usize,
    depth: usize,
    a_stride: usize,
    b_stride: usize,
    a: *const f16,
    b: *const f16,
    c: *mut f32,
) {
    let amx_depth = depth / 32 * 32;
    if rows >= 8 && cols >= 16 && amx_depth != 0 && amx_ready() {
        packed_gemm_amx::<ADD>(rows, cols, amx_depth, a_stride, b_stride, a, b, c);
        if amx_depth != depth {
            packed_gemm_simd::<true>(
                rows,
                cols,
                depth - amx_depth,
                a_stride,
                b_stride,
                a.add(amx_depth),
                b.add(amx_depth * b_stride),
                c,
            );
        }
    } else {
        packed_gemm_simd::<ADD>(rows, cols, depth, a_stride, b_stride, a, b, c);
    }
}

pub(super) fn amx_ready() -> bool {
    AMX_READY.with(|ready| *ready)
}

thread_local! {
    static AMX_READY: bool = std::is_x86_feature_detected!("amx-tile")
        && std::is_x86_feature_detected!("amx-fp16")
        && unsafe { request_amx_permission() };
}

#[target_feature(enable = "amx-tile,amx-fp16")]
unsafe fn packed_gemm_amx<const ADD: bool>(
    rows: usize,
    cols: usize,
    depth: usize,
    a_stride: usize,
    b_stride: usize,
    a: *const f16,
    b: *const f16,
    c: *mut f32,
) {
    let mut configured = (0, 0);
    let c_stride = cols * size_of::<f32>();
    let a_bytes = a_stride * size_of::<f16>();
    let b_bytes = b_stride * 2 * size_of::<f16>();
    for row in (0..rows).step_by(16) {
        let height = (rows - row).min(16);
        for col in (0..cols).step_by(32) {
            let width = (cols - col).min(32);
            if configured != (height, width) {
                _tile_loadconfig(TileConfig::gemm(height, width).as_ptr());
                configured = (height, width);
            }
            let dst = c.add(row * cols + col);
            if ADD {
                _tile_loadd::<0>(dst.cast(), c_stride);
                if width > 16 {
                    _tile_loadd::<1>(dst.add(16).cast(), c_stride);
                }
            } else {
                _tile_zero::<0>();
                if width > 16 {
                    _tile_zero::<1>();
                }
            }
            for k in (0..depth).step_by(32) {
                _tile_loadd::<2>(a.add(row * a_stride + k).cast(), a_bytes);
                let rhs = b.add(k * b_stride + col * 2);
                _tile_loadd::<3>(rhs.cast(), b_bytes);
                _tile_dpfp16ps::<0, 2, 3>();
                if width > 16 {
                    _tile_loadd::<4>(rhs.add(32).cast(), b_bytes);
                    _tile_dpfp16ps::<1, 2, 4>();
                }
            }
            _tile_stored::<0>(dst.cast(), c_stride);
            if width > 16 {
                _tile_stored::<1>(dst.add(16).cast(), c_stride);
            }
        }
    }
    _tile_release();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires OS permission for AMX-FP16 tiles"]
    fn amx_tile_and_avx512_tail_match_packed_gemm_reference() {
        assert!(available() && amx_ready());
        const M: usize = 19;
        const N: usize = 34;
        const K: usize = 66;
        let sample = |index: usize| ((index % 31) as f32 - 15.0) as f16 * 0.03125;
        let a: Vec<_> = (0..M * K).map(sample).collect();
        let b: Vec<_> = (0..K * N).map(|index| sample(index * 7)).collect();
        let mut packed = vec![0.0; K * N];
        for k in 0..K {
            for n in 0..N {
                packed[(k / 2) * N * 2 + n * 2 + k % 2] = b[k * N + n];
            }
        }
        let mut hybrid = vec![0.0; M * N];
        let mut avx = vec![0.0; M * N];
        unsafe {
            packed_gemm::<false>(
                M,
                N,
                K,
                K,
                N,
                a.as_ptr(),
                packed.as_ptr(),
                hybrid.as_mut_ptr(),
            );
            packed_gemm_simd::<false>(M, N, K, K, N, a.as_ptr(), packed.as_ptr(), avx.as_mut_ptr());
        }
        for m in 0..M {
            for n in 0..N {
                let expected: f32 = (0..K)
                    .map(|k| a[m * K + k] as f32 * b[k * N + n] as f32)
                    .sum();
                assert_eq!(hybrid[m * N + n], expected);
                assert_eq!(avx[m * N + n], expected);
            }
        }
    }
}
