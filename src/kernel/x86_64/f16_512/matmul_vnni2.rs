//! AVX512 microkernels for shared VNNI2 weights.

use std::arch::x86_64::{
    __m512h, __m512i, _mm512_castsi512_ph, _mm512_cvtepi32_epi16, _mm512_cvtph_ps, _mm512_fmadd_ph,
    _mm512_fmadd_ps, _mm512_loadu_ph, _mm512_loadu_si512, _mm512_mask_storeu_ps,
    _mm512_maskz_loadu_epi32, _mm512_maskz_loadu_ps, _mm512_permutex2var_epi16, _mm512_set1_ph,
    _mm512_set1_ps, _mm512_setzero_ph, _mm512_setzero_ps, _mm512_srli_epi32, _mm512_storeu_ph,
};
use std::f16;

#[target_feature(enable = "avx512f,avx512bw")]
pub(in crate::kernel::x86_64) unsafe fn packed_gemm_simd<const ADD: bool>(
    rows: usize,
    cols: usize,
    depth: usize,
    a_stride: usize,
    b_stride: usize,
    a: *const f16,
    b: *const f16,
    c: *mut f32,
) {
    // Reuse each decoded B vector across four output rows.
    for row in (0..rows).step_by(4) {
        let tile_rows = (rows - row).min(4);
        for col in (0..cols).step_by(16) {
            let mask = (u16::MAX as u32 >> (16 - (cols - col).min(16))) as u16;
            let mut sums = [_mm512_setzero_ps(); 4];
            if ADD {
                for (r, sum) in sums[..tile_rows].iter_mut().enumerate() {
                    *sum = _mm512_maskz_loadu_ps(mask, c.add((row + r) * cols + col));
                }
            }
            for pair in 0..depth / 2 {
                let packed =
                    _mm512_maskz_loadu_epi32(mask, b.add((pair * b_stride + col) * 2).cast());
                let even = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(packed));
                let odd = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(packed)));
                for (r, sum) in sums[..tile_rows].iter_mut().enumerate() {
                    let lhs = a.add((row + r) * a_stride + pair * 2);
                    *sum = _mm512_fmadd_ps(_mm512_set1_ps(*lhs as f32), even, *sum);
                    *sum = _mm512_fmadd_ps(_mm512_set1_ps(*lhs.add(1) as f32), odd, *sum);
                }
            }
            for (r, sum) in sums[..tile_rows].iter().enumerate() {
                _mm512_mask_storeu_ps(c.add((row + r) * cols + col), mask, *sum);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512bw")]
pub(in crate::kernel::x86_64) unsafe fn pair_lanes() -> (__m512i, __m512i) {
    const EVEN: [i16; 32] = {
        let mut lanes = [0; 32];
        let mut i = 0;
        while i < lanes.len() {
            lanes[i] = (2 * i) as i16;
            i += 1;
        }
        lanes
    };
    const ODD: [i16; 32] = {
        let mut lanes = EVEN;
        let mut i = 0;
        while i < lanes.len() {
            lanes[i] += 1;
            i += 1;
        }
        lanes
    };
    (
        _mm512_loadu_si512(EVEN.as_ptr().cast()),
        _mm512_loadu_si512(ODD.as_ptr().cast()),
    )
}

#[inline]
#[target_feature(enable = "avx512fp16,avx512bw")]
unsafe fn unpack_pair(weights: *const f16, lanes: (__m512i, __m512i)) -> (__m512h, __m512h) {
    let lo = _mm512_loadu_si512(weights.cast());
    let hi = _mm512_loadu_si512(weights.add(32).cast());
    (
        _mm512_castsi512_ph(_mm512_permutex2var_epi16(lo, lanes.0, hi)),
        _mm512_castsi512_ph(_mm512_permutex2var_epi16(lo, lanes.1, hi)),
    )
}

#[inline]
#[target_feature(enable = "avx512fp16")]
unsafe fn accumulate_pair(acc: __m512h, a: (__m512h, __m512h), b: (__m512h, __m512h)) -> __m512h {
    _mm512_fmadd_ph(a.1, b.1, _mm512_fmadd_ph(a.0, b.0, acc))
}

#[inline]
#[target_feature(enable = "avx512fp16,avx512bw")]
pub(in crate::kernel::x86_64) unsafe fn projection_tile<const ROWS: usize>(
    depth: usize,
    output_stride: usize,
    panel_width: usize,
    input: *const f16,
    weights: *const f16,
    residual: Option<*const f16>,
    output: *mut f16,
    even_lanes: __m512i,
    odd_lanes: __m512i,
) {
    let mut acc = [_mm512_setzero_ph(); ROWS];
    if let Some(residual) = residual {
        for (row, acc) in acc.iter_mut().enumerate() {
            *acc = _mm512_loadu_ph(residual.add(row * output_stride));
        }
    }
    for k in (0..depth).step_by(2) {
        let pair = unpack_pair(weights.add(k * panel_width), (even_lanes, odd_lanes));
        // Reuse the unpacked weights while preserving each row's K order.
        for (row, acc) in acc.iter_mut().enumerate() {
            let a = input.add(row * depth + k);
            let input = (_mm512_set1_ph(*a), _mm512_set1_ph(*a.add(1)));
            *acc = accumulate_pair(*acc, input, pair);
        }
    }
    for (row, acc) in acc.into_iter().enumerate() {
        _mm512_storeu_ph(output.add(row * output_stride), acc);
    }
}

#[inline]
#[target_feature(enable = "avx512fp16,avx512bw")]
pub(in crate::kernel::x86_64) unsafe fn gate_up_tile<const ROWS: usize>(
    depth: usize,
    panel_width: usize,
    input: [*const f16; ROWS],
    gate: *const f16,
    up: *const f16,
    output: *mut f16,
    output_stride: usize,
    lanes: (__m512i, __m512i),
) {
    let mut gate_acc = [_mm512_setzero_ph(); ROWS];
    let mut up_acc = [_mm512_setzero_ph(); ROWS];
    for k in (0..depth).step_by(2) {
        let gate_pair = unpack_pair(gate.add(k * panel_width), lanes);
        let up_pair = unpack_pair(up.add(k * panel_width), lanes);
        for row in 0..ROWS {
            let a = input[row].add(k);
            let input = (_mm512_set1_ph(*a), _mm512_set1_ph(*a.add(1)));
            gate_acc[row] = accumulate_pair(gate_acc[row], input, gate_pair);
            up_acc[row] = accumulate_pair(up_acc[row], input, up_pair);
        }
    }
    for row in 0..ROWS {
        let result = super::silu::silu_mul_vector(gate_acc[row], up_acc[row]);
        _mm512_storeu_ph(output.add(row * output_stride), result);
    }
}
