use std::cell::RefCell;
use std::f16;

use crate::kernel::x86_64::f16_512::matmul_vnni2::{gate_up_tile, pair_lanes, projection_tile};
use crate::operators::assign::assign;

use super::matmul_vnni2::{amx_ready, available, packed_gemm};

pub(crate) const PANEL: usize = 64;
const ROW_BLOCK: usize = 128;
pub(crate) const MIN_ROWS: usize = 8;

thread_local! {
    static ACCUMULATORS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug)]
pub(crate) struct PrefillProjection {
    weights: Box<[f16]>,
    output_cols: usize,
    reduction_cols: usize,
}

impl PrefillProjection {
    pub(crate) fn new(
        weight_nt: &[f16],
        output_cols: usize,
        reduction_cols: usize,
    ) -> Option<Self> {
        if !std::is_x86_feature_detected!("amx-fp16") {
            return None;
        }
        Self::pack(weight_nt, output_cols, reduction_cols)
    }

    pub(crate) fn pack(
        weight_nt: &[f16],
        output_cols: usize,
        reduction_cols: usize,
    ) -> Option<Self> {
        if !available()
            || output_cols == 0
            || !output_cols.is_multiple_of(PANEL)
            || reduction_cols == 0
            || !reduction_cols.is_multiple_of(32)
        {
            return None;
        }
        assert_eq!(weight_nt.len(), output_cols * reduction_cols);
        let mut weights = vec![0.0; weight_nt.len()];
        for (panel, packed) in weights.chunks_exact_mut(PANEL * reduction_cols).enumerate() {
            for k in 0..reduction_cols {
                for col in 0..PANEL {
                    packed[(k / 2 * PANEL + col) * 2 + k % 2] =
                        weight_nt[(panel * PANEL + col) * reduction_cols + k];
                }
            }
        }
        Some(Self {
            weights: weights.into_boxed_slice(),
            output_cols,
            reduction_cols,
        })
    }

    pub(crate) fn amx_ready() -> bool {
        amx_ready()
    }

    /// Token-layout callers supply a contiguous prefill prefix.
    pub(crate) unsafe fn run_mixed(
        &self,
        input: *const f16,
        residual: Option<*const f16>,
        output: *mut f16,
        rows: usize,
        prefill_rows: usize,
        threads: usize,
        worker: usize,
    ) {
        let amx_rows = if prefill_rows >= MIN_ROWS && Self::amx_ready() {
            prefill_rows
        } else {
            0
        };
        if amx_rows != 0 {
            self.run_packed(input, residual, output, amx_rows, threads, worker);
        }
        if amx_rows < rows {
            let offset = amx_rows * self.output_cols;
            self.run_packed_avx(
                input.add(amx_rows * self.reduction_cols),
                residual.map(|ptr| ptr.add(offset)),
                output.add(offset),
                rows - amx_rows,
                threads,
                worker,
            );
        }
    }

    /// Each worker owns disjoint column panels. The caller provides valid
    /// storage for all active rows and keeps inputs and residuals live.
    pub(crate) unsafe fn run(
        &self,
        input: *const f16,
        residual: *const f16,
        output: *mut f16,
        rows: usize,
        threads: usize,
        worker: usize,
    ) {
        self.run_packed(input, Some(residual), output, rows, threads, worker);
    }

    pub(crate) unsafe fn run_packed(
        &self,
        input: *const f16,
        residual: Option<*const f16>,
        output: *mut f16,
        rows: usize,
        threads: usize,
        worker: usize,
    ) {
        let cols = self.output_cols;
        let depth = self.reduction_cols;
        let Some((begin, end)) = assign(cols / PANEL, threads, worker) else {
            return;
        };
        ACCUMULATORS.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            scratch.resize(rows.min(ROW_BLOCK) * PANEL, 0.0);
            for panel in begin..end {
                let weight = self.weights.as_ptr().add(panel * PANEL * depth);
                for row in (0..rows).step_by(ROW_BLOCK) {
                    let count = (rows - row).min(ROW_BLOCK);
                    packed_gemm::<false>(
                        count,
                        PANEL,
                        depth,
                        depth,
                        PANEL,
                        input.add(row * depth),
                        weight,
                        scratch.as_mut_ptr(),
                    );
                    for local_row in 0..count {
                        let offset = (row + local_row) * cols + panel * PANEL;
                        for col in 0..PANEL {
                            let acc = scratch[local_row * PANEL + col];
                            *output.add(offset + col) = match residual {
                                Some(residual) => (acc + *residual.add(offset + col) as f32) as f16,
                                None => acc as f16,
                            };
                        }
                    }
                }
            }
        });
    }

    #[target_feature(enable = "avx512fp16,avx512bw")]
    pub(crate) unsafe fn run_avx(
        &self,
        input: *const f16,
        residual: *const f16,
        output: *mut f16,
        rows: usize,
        threads: usize,
        worker: usize,
    ) {
        self.run_avx_tiles::<1>(input, Some(residual), output, rows, threads, worker);
    }

    #[target_feature(enable = "avx512fp16,avx512bw")]
    pub(crate) unsafe fn run_packed_avx(
        &self,
        input: *const f16,
        residual: Option<*const f16>,
        output: *mut f16,
        rows: usize,
        threads: usize,
        worker: usize,
    ) {
        self.run_avx_tiles::<3>(input, residual, output, rows, threads, worker);
    }

    #[target_feature(enable = "avx512fp16,avx512bw")]
    unsafe fn run_avx_tiles<const ROW_TILE: usize>(
        &self,
        input: *const f16,
        residual: Option<*const f16>,
        output: *mut f16,
        rows: usize,
        threads: usize,
        worker: usize,
    ) {
        let Some((begin, end)) = assign(self.output_cols / PANEL, threads, worker) else {
            return;
        };
        let (even_lanes, odd_lanes) = pair_lanes();
        for panel in begin..end {
            let weights = self
                .weights
                .as_ptr()
                .add(panel * PANEL * self.reduction_cols);
            for row in (0..rows).step_by(ROW_TILE) {
                let count = (rows - row).min(ROW_TILE);
                for col in (0..PANEL).step_by(32) {
                    let offset = row * self.output_cols + panel * PANEL + col;
                    let input = input.add(row * self.reduction_cols);
                    let residual = residual.map(|ptr| ptr.add(offset));
                    let output = output.add(offset);
                    let weights = weights.add(2 * col);
                    match count {
                        1 => projection_tile::<1>(
                            self.reduction_cols,
                            self.output_cols,
                            PANEL,
                            input,
                            weights,
                            residual,
                            output,
                            even_lanes,
                            odd_lanes,
                        ),
                        2 => projection_tile::<2>(
                            self.reduction_cols,
                            self.output_cols,
                            PANEL,
                            input,
                            weights,
                            residual,
                            output,
                            even_lanes,
                            odd_lanes,
                        ),
                        _ => projection_tile::<3>(
                            self.reduction_cols,
                            self.output_cols,
                            PANEL,
                            input,
                            weights,
                            residual,
                            output,
                            even_lanes,
                            odd_lanes,
                        ),
                    }
                }
            }
        }
    }
    /// The two projections each own one panel and share the token-major input.
    #[target_feature(enable = "avx512fp16,avx512bw")]
    pub(crate) unsafe fn run_gate_up_avx(
        &self,
        up: &Self,
        input: *const f16,
        tokens: &[usize],
        output: *mut f16,
        output_stride: usize,
    ) {
        debug_assert_eq!(self.output_cols, PANEL);
        debug_assert_eq!(up.output_cols, PANEL);
        debug_assert_eq!(self.reduction_cols, up.reduction_cols);
        let depth = self.reduction_cols;
        let lanes = pair_lanes();
        for (tile, tokens) in tokens.chunks(3).enumerate() {
            for col in (0..PANEL).step_by(32) {
                let gate = self.weights.as_ptr().add(2 * col);
                let up = up.weights.as_ptr().add(2 * col);
                let output = output.add(tile * 3 * output_stride + col);
                match tokens {
                    &[a] => gate_up_tile(
                        depth,
                        PANEL,
                        [input.add(a * depth)],
                        gate,
                        up,
                        output,
                        output_stride,
                        lanes,
                    ),
                    &[a, b] => gate_up_tile(
                        depth,
                        PANEL,
                        [input.add(a * depth), input.add(b * depth)],
                        gate,
                        up,
                        output,
                        output_stride,
                        lanes,
                    ),
                    &[a, b, c] => gate_up_tile(
                        depth,
                        PANEL,
                        [
                            input.add(a * depth),
                            input.add(b * depth),
                            input.add(c * depth),
                        ],
                        gate,
                        up,
                        output,
                        output_stride,
                        lanes,
                    ),
                    _ => unreachable!("chunks contain one to three tokens"),
                }
            }
        }
    }
}
