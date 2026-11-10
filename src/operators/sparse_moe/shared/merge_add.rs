// === operators/sparse_moe/shared/merge_add.rs ===
#![allow(non_snake_case)]

use std::marker::PhantomData;
use std::ops::Add;

use crate::operators::assign::assign;
use crate::operators::send_sync_ptr::{ConstPtr, MutPtr};

// Variable naming used in this operator:
// - active_token_count: number of token rows handled by this run().
// - hidden_size / hidden_index: hidden columns in each token row.
// - num_experts_per_token / topk_slot: number of routed expert outputs merged per token.
// - token_id: token row currently being merged.
// 本算子的变量命名约定：
// - active_token_count：本次 run() 实际处理的 token 行数。
// - hidden_size / hidden_index：每个 token 行中的 hidden 列。
// - num_experts_per_token / topk_slot：每个 token 需要合并的 routed expert 输出数量。
// - token_id：当前正在合并的 token 行。

/// Accumulate routed expert outputs onto the base already present in the output block.
/// 在输出块中已有的基址上累加 routed expert 输出。
pub trait SharedMergeAddTrait<T> {
    /// out_row[j] += add_row[j].
    fn merge_add(&self, out_row: *mut T, add_row: *const T, len: usize);
}

/// Pure routed accumulator: `out[b] += Σ_slot routed_out[b, slot]`.
/// 纯 routed 累加器：`out[b] += Σ_slot routed_out[b, slot]`。
///
/// The base (`residual + sigmoid(dot(x, shared_gate_weight))·shared_down`) is already written
/// into the output block by `SharedDown` Phase A, which uses the exact same tensor name so the
/// `MemPool` aliases the very same `[num_tokens,H]` buffer. This operator therefore only adds the
/// routed slots; it no longer reads residual / shared / gate / input_hidden, and it no longer
/// resets routing counters (the router `softmax_norm`/`topk_norm` owns that reset).
/// 基址（`residual + sigmoid(dot(x, shared_gate_weight))·shared_down`）已由 `SharedDown` 阶段 A
/// 写入输出块：二者使用完全相同的 tensor name，内存池据此复用同一 `[num_tokens,H]` 缓冲。
/// 因此本算子只累加 routed slot，不再读取 residual / shared / gate / input_hidden，
/// 也不再复位路由计数（复位由路由器 `softmax_norm`/`topk_norm` 负责）。
///
/// Compute is plain scalar Rust; no f16 / AVX-512 specialization yet.
/// compute 为普通标量 Rust；暂不做 f16 / AVX-512 特化。
#[derive(Clone)]
pub struct SharedMergeAdd<T> {
    pub input_ptr: ConstPtr<T>, // Routed expert outputs: [num_tokens,K,H].
    pub output_ptr: MutPtr<T>,  // Output block holding the down-written base: [num_tokens,H].

    pub num_experts_per_token: usize,
    pub hidden_size: usize,
    pub token_count: usize,

    pub decode_only_flag: bool,

    _marker: PhantomData<T>,
}

impl<T> SharedMergeAdd<T> {
    pub fn new(
        input_ptr: *const T,         // Routed expert outputs: [num_tokens,K,H].
        output_ptr: *mut T,          // Output block with down-written base: [num_tokens,H].
        num_experts_per_token: usize,
        hidden_size: usize,
        token_count: usize,
        decode_only_flag: bool,
    ) -> Self {
        Self {
            input_ptr: ConstPtr { ptr: input_ptr },
            output_ptr: MutPtr { ptr: output_ptr },
            num_experts_per_token,
            hidden_size,
            token_count,
            decode_only_flag,
            _marker: PhantomData,
        }
    }
}

impl<T> SharedMergeAdd<T>
where
    T: Copy + Add<Output = T>,
{
    pub fn run(
        &self,
        _prefill_size: usize,
        _decode_size: usize,
        _total_size: usize,
        lift_size: usize,
        thread_num: usize,
        thread_id: usize,
    ) {
        unsafe {
            let thread_num = thread_num.max(1);

            // Active token range must match SharedDown Phase A (which wrote the base).
            // 处理的 token 范围必须与写入基址的 SharedDown 阶段 A 一致。
            let active_token_count = if self.decode_only_flag {
                lift_size
            } else {
                _total_size
            };
            let hidden_size = self.hidden_size;
            let num_experts_per_token = self.num_experts_per_token;

            // Split by token rows, then accumulate routed slots onto the existing base.
            // 按 token 行切分，然后在已有基址上累加 routed slot。
            if let Some((token_begin, token_end)) =
                assign(active_token_count, thread_num, thread_id)
            {
                let input_base = self.input_ptr.ptr;
                let output_base = self.output_ptr.ptr;

                for token_id in token_begin..token_end {
                    let output_row = output_base.add(token_id * hidden_size);
                    let input_token_base =
                        input_base.add(token_id * (num_experts_per_token * hidden_size));
                    for topk_slot in 0..num_experts_per_token {
                        let expert_output_row = input_token_base.add(topk_slot * hidden_size);
                        self.merge_add(output_row, expert_output_row, hidden_size);
                    }
                }
            }
        }
    }
}

/* -------------------- SharedMergeAddTrait scalar implementation -------------------- */
/* -------------------- SharedMergeAddTrait 标量实现 -------------------- */

impl<T> SharedMergeAddTrait<T> for SharedMergeAdd<T>
where
    T: Copy + Add<Output = T>,
{
    /// merge_add: out_row[j] += add_row[j].
    /// merge_add：out_row[j] += add_row[j]。
    fn merge_add(&self, out_row: *mut T, add_row: *const T, len: usize) {
        unsafe {
            for hidden_index in 0..len {
                let output_value = *out_row.add(hidden_index);
                let add_value = *add_row.add(hidden_index);
                *out_row.add(hidden_index) = output_value + add_value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: usize = 16;
    const K: usize = 2; // num_experts_per_token

    fn run_and_verify(num_tokens: usize, run_batch: usize, cpu_num: usize) {
        // Routed expert outputs [num_tokens,K,H].
        let mut input = vec![0.0f32; num_tokens * K * H];
        // The base that SharedDown Phase A is expected to have already written into the output block.
        let base: Vec<f32> = (0..num_tokens * H)
            .map(|i| 0.1 * (i / H) as f32 + 0.001 * (i % H) as f32)
            .collect();
        // Output starts as the down-written base; merge only accumulates routed slots on top.
        let mut out = base.clone();

        for t in 0..num_tokens {
            for h in 0..H {
                for s in 0..K {
                    input[t * (K * H) + s * H + h] =
                        0.01 * (s as f32 + 1.0) + 0.002 * t as f32 + 0.0003 * h as f32;
                }
            }
        }

        let op = SharedMergeAdd::<f32>::new(
            input.as_ptr(),
            out.as_mut_ptr(),
            K,
            H,
            num_tokens,
            false,
        );
        for tid in 0..cpu_num {
            op.run(run_batch, 0, run_batch, run_batch, cpu_num, tid);
        }

        // In-range rows: base + Σ slots routed.
        for t in 0..run_batch {
            for h in 0..H {
                let mut exp = base[t * H + h];
                for s in 0..K {
                    exp += input[t * (K * H) + s * H + h];
                }
                assert!(
                    (out[t * H + h] - exp).abs() < 1e-4,
                    "merge mismatch t={} h={} got={} exp={}",
                    t,
                    h,
                    out[t * H + h],
                    exp
                );
            }
        }

        // Rows beyond run_batch must keep the base untouched (no accumulation).
        for t in run_batch..num_tokens {
            for h in 0..H {
                assert!(
                    (out[t * H + h] - base[t * H + h]).abs() < 1e-6,
                    "out-of-range row changed t={} h={} got={}",
                    t,
                    h,
                    out[t * H + h]
                );
            }
        }
    }

    #[test]
    fn test_shared_merge_single_thread() {
        run_and_verify(5, 5, 1);
    }

    #[test]
    fn test_shared_merge_multithread() {
        run_and_verify(8, 8, 4);
    }

    #[test]
    fn test_shared_merge_run_batch_smaller_than_capacity() {
        run_and_verify(6, 3, 2);
    }
}
