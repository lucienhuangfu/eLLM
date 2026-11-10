// === operators/sparse_moe/shared/down.rs ===
#![allow(non_snake_case)]

use std::marker::PhantomData;
use std::ops::{Add, Mul};
use std::sync::atomic::Ordering;

use crate::num_traits::Sigmoid;
use crate::operators::assign::assign;
use crate::operators::sparse_moe::routing::MoeRouting;
use crate::operators::send_sync_ptr::{ConstPtr, MutPtr};

// Variable naming used in this operator:
// - output_cols: down-projection output hidden H columns.
// - inter / shared_inter: routed / shared intermediate size (reduction dimension).
// - token_id: input row; topk_slot: token-major output slot for one expert route.
// - route_idx: sequential compact index in routed_nonlin.
// 本算子的变量命名约定：
// - output_cols：down 投影输出的 hidden H 列。
// - inter / shared_inter：routed / shared intermediate 大小（规约维度）。
// - token_id：输入行；topk_slot：某个 expert route 在 token-major 输出中的 slot。
// - route_idx：routed_nonlin 中的顺序 compact 索引。

/// Shared expert + routed experts down: nonlin × down GEMM (× route score for routed).
/// shared expert 与 routed experts 的 down：nonlin × down GEMM（routed 乘以路由分数）。
///
/// run() executes two phases in a fixed order:
///   Phase A (base): writes the final output block `output[b] = residual[b] +
///     sigmoid(dot(x[b], shared_gate_weight)) * (shared_nonlin[b] × shared_down)`; when the
///     shared branch is absent this degenerates to `output[b] = residual[b]`.
///   Phase B (routed, non-shared): ROUTED_NONLIN[route_idx,I] × routed_down × score → ROUTED_OUT[token,slot,H].
/// run() 按固定顺序执行两阶段：
///   阶段 A（基址）：向最终输出块写入 `output = residual + sigmoid(dot(x, shared_gate_weight))·(shared_nonlin × shared_down)`；
///     无 shared 分支时退化为 `output = residual`。
///   阶段 B（routed，稀疏）：ROUTED_NONLIN × routed_down × score → ROUTED_OUT。
///
/// Weight layouts (NT, row = output dim, stride = reduction dim):
///   routed  down [E][H,I] stride I.
///   shared  down [H,Is]  stride Is.
/// Compute is plain scalar Rust; no f16 / AVX-512 specialization yet.
#[derive(Clone)]
pub struct SharedDown<T> {
    // Nonlin inputs (from SharedGateUp).
    pub routed_nonlin_ptr: ConstPtr<T>, // compact [total_routes_cap, I].
    pub shared_nonlin_ptr: ConstPtr<T>, // [B, Is].

    // Down weights (NT).
    pub down_nt_ptr: ConstPtr<T>,        // routed [E,H,I]
    pub shared_down_nt_ptr: ConstPtr<T>, // shared [H,Is]

    // Shared-expert gate + base inputs (moved here from merge).
    pub input_hidden_ptr: ConstPtr<T>,       // MoE block input x [B,H].
    pub shared_gate_weight_ptr: ConstPtr<T>, // shared gate weight [H]; null => routed-only.
    pub residual_ptr: ConstPtr<T>,           // residual rows [B,H].

    pub routing: MoeRouting<T>,

    // Outputs.
    pub routed_output_ptr: MutPtr<T>, // [B,K,H].
    pub output_ptr: MutPtr<T>,        // [B,H] shared base + merge accumulator block.

    pub batch: usize,
    pub inter: usize,
    pub shared_inter: usize,
    pub hidden: usize,
    pub num_experts: usize,
    pub num_topk: usize,
    pub decode_only_flag: bool,

    // === per-thread scratch for route enumeration ===
    routed_tokens_pool: Box<[usize]>,
    routed_slots_pool: Box<[usize]>,
    routed_scores_pool: Box<[T]>,
    routed_stride: usize,

    _marker: PhantomData<T>,
}

impl<T> SharedDown<T>
where
    T: Copy + Default,
{
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        routed_nonlin_ptr: *const T,  // [total_routes_cap, I]
        shared_nonlin_ptr: *const T,  // [B, Is]
        down_nt_ptr: *const T,        // [E,H,I] NT
        shared_down_nt_ptr: *const T, // [H,Is] NT
        input_hidden_ptr: *const T,       // [B,H]
        shared_gate_weight_ptr: *const T, // [H]
        residual_ptr: *const T,           // [B,H]
        routing: MoeRouting<T>,
        routed_output_ptr: *mut T, // [B,K,H]
        output_ptr: *mut T,        // [B,H]
        batch: usize,
        inter: usize,
        shared_inter: usize,
        hidden: usize,
        num_experts: usize,
        num_topk: usize,
        decode_only_flag: bool,
    ) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(16);

        let routed_stride = num_experts * routing.capacity_per_expert;
        let routed_tokens_pool = vec![0usize; threads * routed_stride].into_boxed_slice();
        let routed_slots_pool = vec![0usize; threads * routed_stride].into_boxed_slice();
        let routed_scores_pool = vec![T::default(); threads * routed_stride].into_boxed_slice();

        Self {
            routed_nonlin_ptr: ConstPtr {
                ptr: routed_nonlin_ptr,
            },
            shared_nonlin_ptr: ConstPtr {
                ptr: shared_nonlin_ptr,
            },
            down_nt_ptr: ConstPtr { ptr: down_nt_ptr },
            shared_down_nt_ptr: ConstPtr {
                ptr: shared_down_nt_ptr,
            },
            input_hidden_ptr: ConstPtr {
                ptr: input_hidden_ptr,
            },
            shared_gate_weight_ptr: ConstPtr {
                ptr: shared_gate_weight_ptr,
            },
            residual_ptr: ConstPtr {
                ptr: residual_ptr,
            },

            routing,
            routed_output_ptr: MutPtr {
                ptr: routed_output_ptr,
            },
            output_ptr: MutPtr {
                ptr: output_ptr,
            },

            batch,
            inter,
            shared_inter,
            hidden,
            num_experts,
            num_topk,
            decode_only_flag,

            routed_tokens_pool,
            routed_slots_pool,
            routed_scores_pool,
            routed_stride,

            _marker: PhantomData,
        }
    }
}

impl<T> SharedDown<T>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Default + Sigmoid,
{
    /// Build the flat routed-route table (token / slot / score) for this thread.
    #[inline]
    unsafe fn build_routes(
        &self,
        thread_id: usize,
        active_token_count: usize,
    ) -> (&[usize], &[usize], &[T], usize) {
        let tokens_ptr = self
            .routed_tokens_pool
            .as_ptr()
            .wrapping_add(thread_id * self.routed_stride) as *mut usize;
        let slots_ptr = self
            .routed_slots_pool
            .as_ptr()
            .wrapping_add(thread_id * self.routed_stride) as *mut usize;
        let scores_ptr = self
            .routed_scores_pool
            .as_ptr()
            .wrapping_add(thread_id * self.routed_stride) as *mut T;

        let mut count = 0usize;
        for expert_id in 0..self.num_experts {
            let routed_token_count =
                (&*self.routing.expert_counts.ptr.add(expert_id)).load(Ordering::Acquire);
            if routed_token_count == 0 {
                continue;
            }
            let routed_token_count = routed_token_count.min(active_token_count);
            for expert_queue_pos in 0..routed_token_count {
                let route_offset = self.routing.expert_offset(expert_id, expert_queue_pos);
                let token_id = *self.routing.index_tensor.ptr.add(route_offset);
                let token_topk_row = self.routing.topk_indices.ptr.add(token_id * self.num_topk);
                let mut topk_slot = 0usize;
                for slot_index in 0..self.num_topk {
                    if *token_topk_row.add(slot_index) == expert_id {
                        topk_slot = slot_index;
                        break;
                    }
                }
                *tokens_ptr.add(count) = token_id;
                *slots_ptr.add(count) = topk_slot;
                *scores_ptr.add(count) = *self.routing.score_tensor.ptr.add(route_offset);
                count += 1;
            }
        }

        (
            std::slice::from_raw_parts(tokens_ptr, count),
            std::slice::from_raw_parts(slots_ptr, count),
            std::slice::from_raw_parts(scores_ptr, count),
            count,
        )
    }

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
            let active_token_count = if self.decode_only_flag {
                lift_size
            } else {
                _total_size
            };

            let hidden = self.hidden;

            /* ---------------- Phase A: base = residual (+ gated shared) ---------------- */
            if let Some((task_begin, task_end)) =
                assign(active_token_count, thread_num, thread_id)
            {
                let output_base = self.output_ptr.ptr;
                let residual_base = self.residual_ptr.ptr;
                let shared_active =
                    self.shared_inter > 0 && !self.shared_gate_weight_ptr.ptr.is_null();

                if shared_active {
                    let sdown_nt = self.shared_down_nt_ptr.ptr; // [H,Is] stride Is
                    let shared_nonlin_base = self.shared_nonlin_ptr.ptr;
                    let input_hidden_base = self.input_hidden_ptr.ptr;
                    let gate_w = self.shared_gate_weight_ptr.ptr;
                    let is = self.shared_inter;

                    for token_id in task_begin..task_end {
                        let nonlin_row = shared_nonlin_base.add(token_id * is);
                        let out_row = output_base.add(token_id * hidden);
                        let res_row = residual_base.add(token_id * hidden);
                        let x_row = input_hidden_base.add(token_id * hidden);

                        // gate = sigmoid(dot(x[b], shared_gate_weight))
                        let mut gate_acc = T::default();
                        for h in 0..hidden {
                            gate_acc = gate_acc + *x_row.add(h) * *gate_w.add(h);
                        }
                        let gate = gate_acc.sigmoid();

                        for h in 0..hidden {
                            let down_row = sdown_nt.add(h * is);
                            let mut acc = T::default();
                            for j in 0..is {
                                acc = acc + *nonlin_row.add(j) * *down_row.add(j);
                            }
                            *out_row.add(h) = *res_row.add(h) + gate * acc;
                        }
                    }
                } else {
                    // routed-only: base = residual.
                    for token_id in task_begin..task_end {
                        let out_row = output_base.add(token_id * hidden);
                        let res_row = residual_base.add(token_id * hidden);
                        for h in 0..hidden {
                            *out_row.add(h) = *res_row.add(h);
                        }
                    }
                }
            }

            /* ---------------- Phase B: routed experts down (non-shared) ---------------- */
            let down_nt_base = self.down_nt_ptr.ptr; // [E,H,I] stride I
            let routed_nonlin_base = self.routed_nonlin_ptr.ptr;
            let routed_output_base = self.routed_output_ptr.ptr; // [B,K,H]
            let inter = self.inter;
            let expert_down_stride = hidden * inter;

            let (routed_tokens, routed_slots, routed_scores, total_routes) =
                self.build_routes(thread_id, active_token_count);

            if let Some((task_begin, task_end)) = assign(total_routes, thread_num, thread_id) {
                for route_idx in task_begin..task_end {
                    let token_id = routed_tokens[route_idx];
                    let topk_slot = routed_slots[route_idx];
                    let route_weight = routed_scores[route_idx];

                    // Determine expert for this route.
                    let expert_id = self.expert_for_route(route_idx, active_token_count);

                    let nonlin_row = routed_nonlin_base.add(route_idx * inter);
                    let down_e = down_nt_base.add(expert_id * expert_down_stride);
                    let out_row = routed_output_base
                        .add(token_id * (self.num_topk * hidden) + topk_slot * hidden);

                    for h in 0..hidden {
                        let down_row = down_e.add(h * inter);
                        let mut acc = T::default();
                        for j in 0..inter {
                            acc = acc + *nonlin_row.add(j) * *down_row.add(j);
                        }
                        *out_row.add(h) = acc * route_weight;
                    }
                }
            }
        }
    }

    /// Given a sequential route_idx, determine the expert_id.
    #[inline]
    unsafe fn expert_for_route(&self, route_idx: usize, active_token_count: usize) -> usize {
        let mut cumulative = 0usize;
        for expert_id in 0..self.num_experts {
            let cnt = (&*self.routing.expert_counts.ptr.add(expert_id)).load(Ordering::Acquire);
            if cnt == 0 {
                continue;
            }
            let cnt = cnt.min(active_token_count);
            cumulative += cnt;
            if route_idx < cumulative {
                return expert_id;
            }
        }
        self.num_experts.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::sparse_moe::routing::routing_from_dense;

    #[inline]
    fn sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    const B: usize = 5;
    const H: usize = 16;
    const I: usize = 8;
    const IS: usize = 12;
    const E: usize = 2;
    const KTOP: usize = 2;

    #[inline]
    fn slot_of(topk: &[usize], b: usize, e: usize) -> usize {
        let row = &topk[b * KTOP..b * KTOP + KTOP];
        row.iter().position(|&x| x == e).unwrap_or(0)
    }

    fn run_and_verify(cpu_num: usize) {
        // Pre-computed nonlin inputs.
        let mut shared_nonlin = vec![0.0f32; B * IS];
        for b in 0..B {
            for j in 0..IS {
                shared_nonlin[b * IS + j] = 0.01 * b as f32 + 0.005 * j as f32 - 0.02;
            }
        }

        // Routed nonlin in compact layout.
        // expert0: tokens {0,1,2} → routes 0,1,2
        // expert1: tokens {2,3}   → routes 3,4
        let routed_cap = B * KTOP;
        let mut routed_nonlin = vec![0.0f32; routed_cap * I];
        for r in 0..5 {
            for j in 0..I {
                routed_nonlin[r * I + j] = 0.02 * r as f32 + 0.003 * j as f32;
            }
        }

        // Down weights.
        let mut down_nt = vec![0.0f32; E * H * I]; // [E,H,I] NT
        for e in 0..E {
            for h in 0..H {
                for j in 0..I {
                    down_nt[e * (H * I) + h * I + j] =
                        0.001 * e as f32 + 0.002 * h as f32 + 0.001 * j as f32 + 0.005;
                }
            }
        }
        let mut sdown_nt = vec![0.0f32; H * IS]; // [H,IS] NT
        for h in 0..H {
            for j in 0..IS {
                sdown_nt[h * IS + j] = 0.002 * h as f32 + 0.001 * j as f32 - 0.01;
            }
        }

        // Routing.
        let mut indice = vec![false; E * B];
        let mut score = vec![0.0f32; E * B];
        let mut topk = vec![0usize; B * KTOP];
        for b in 0..B {
            topk[b * KTOP + 0] = 0;
            topk[b * KTOP + 1] = 1;
        }
        for &b in &[0usize, 1, 2] {
            indice[0 * B + b] = true;
        }
        for &b in &[2usize, 3] {
            indice[1 * B + b] = true;
        }
        for e in 0..E {
            for b in 0..B {
                score[e * B + b] = 0.5 + 0.1 * e as f32 + 0.05 * b as f32;
            }
        }

        // Base inputs (moved here from merge): residual, input_hidden x, shared gate weight.
        let mut residual = vec![0.0f32; B * H];
        let mut input_hidden = vec![0.0f32; B * H];
        let mut shared_gate_weight = vec![0.0f32; H];
        for h in 0..H {
            shared_gate_weight[h] = 0.01 * h as f32 - 0.05;
        }
        for b in 0..B {
            for h in 0..H {
                residual[b * H + h] = 0.1 * b as f32 + 0.001 * h as f32;
                input_hidden[b * H + h] = 0.03 * b as f32 + 0.002 * h as f32 - 0.04;
            }
        }

        let mut routed_out = vec![0.0f32; B * KTOP * H];
        let mut output = vec![0.0f32; B * H];

        unsafe {
            let routing =
                routing_from_dense(E, B, KTOP, indice.as_ptr(), score.as_ptr(), topk.as_ptr());
            let op = SharedDown::<f32>::new(
                routed_nonlin.as_ptr(),
                shared_nonlin.as_ptr(),
                down_nt.as_ptr(),
                sdown_nt.as_ptr(),
                input_hidden.as_ptr(),
                shared_gate_weight.as_ptr(),
                residual.as_ptr(),
                routing,
                routed_out.as_mut_ptr(),
                output.as_mut_ptr(),
                B,
                I,
                IS,
                H,
                E,
                KTOP,
                false,
            );
            for tid in 0..cpu_num {
                op.run(B, 0, B, B, cpu_num, tid);
            }
        }

        // Reference: base = residual + sigmoid(dot(x, gate_w)) * (shared_nonlin × shared_down).
        for b in 0..B {
            let mut dot = 0.0f32;
            for h in 0..H {
                dot += input_hidden[b * H + h] * shared_gate_weight[h];
            }
            let gate = sigmoid_f32(dot);
            for h in 0..H {
                let mut acc = 0.0f32;
                for j in 0..IS {
                    acc += shared_nonlin[b * IS + j] * sdown_nt[h * IS + j];
                }
                let exp = residual[b * H + h] + gate * acc;
                assert!(
                    (output[b * H + h] - exp).abs() < 1e-4,
                    "output mismatch b={} h={} got={} exp={}",
                    b,
                    h,
                    output[b * H + h],
                    exp
                );
            }
        }

        // Reference: routed down.
        // Routes: (expert0,tok0)→route0, (expert0,tok1)→route1, (expert0,tok2)→route2,
        //          (expert1,tok2)→route3, (expert1,tok3)→route4
        let route_expert_token: Vec<(usize, usize)> = vec![(0, 0), (0, 1), (0, 2), (1, 2), (1, 3)];
        let mut routed_ref = vec![0.0f32; B * KTOP * H];
        for (route_idx, &(expert_id, token_id)) in route_expert_token.iter().enumerate() {
            let slot = slot_of(&topk, token_id, expert_id);
            let w = score[expert_id * B + token_id];
            for h in 0..H {
                let mut acc = 0.0f32;
                for j in 0..I {
                    acc +=
                        routed_nonlin[route_idx * I + j] * down_nt[expert_id * (H * I) + h * I + j];
                }
                routed_ref[(token_id * KTOP + slot) * H + h] += w * acc;
            }
        }
        for idx in 0..(B * KTOP * H) {
            assert!(
                (routed_out[idx] - routed_ref[idx]).abs() < 1e-4,
                "routed_out mismatch at {} got={} exp={}",
                idx,
                routed_out[idx],
                routed_ref[idx]
            );
        }
    }

    #[test]
    fn test_down_single_thread() {
        run_and_verify(1);
    }

    #[test]
    fn test_down_multithread() {
        run_and_verify(4);
    }

    #[test]
    fn test_down_shared_inter_zero_writes_residual_base() {
        // routed-only: shared_inter == 0, gate weight null → Phase A base = residual.
        let routed_cap = B * KTOP;
        let routed_nonlin = vec![0.01f32; routed_cap * I];
        let shared_nonlin = vec![0.0f32; 1]; // dummy (never read)
        let down_nt = vec![0.002f32; E * H * I];
        let input_hidden = vec![0.0f32; B * H]; // dummy (never read)
        let residual: Vec<f32> = (0..B * H).map(|i| 0.5 + 0.01 * i as f32).collect();

        let mut indice = vec![false; E * B];
        let score = vec![1.0f32; E * B];
        let mut topk = vec![0usize; B * KTOP];
        for b in 0..B {
            topk[b * KTOP + 0] = 0;
            topk[b * KTOP + 1] = 1;
            indice[0 * B + b] = true;
            indice[1 * B + b] = true;
        }

        let mut routed_out = vec![0.0f32; B * KTOP * H];
        let mut output = vec![-999.0f32; B * H]; // sentinel before down

        unsafe {
            let routing =
                routing_from_dense(E, B, KTOP, indice.as_ptr(), score.as_ptr(), topk.as_ptr());
            let op = SharedDown::<f32>::new(
                routed_nonlin.as_ptr(),
                shared_nonlin.as_ptr(),
                down_nt.as_ptr(),
                std::ptr::null(), // shared_down_nt (never read)
                input_hidden.as_ptr(),
                std::ptr::null(), // shared_gate_weight null => routed-only
                residual.as_ptr(),
                routing,
                routed_out.as_mut_ptr(),
                output.as_mut_ptr(),
                B,
                I,
                0, // shared_inter == 0
                H,
                E,
                KTOP,
                false,
            );
            op.run(B, 0, B, B, 1, 0);
        }

        // Base written by Phase A must equal residual (no shared term).
        for i in 0..(B * H) {
            assert_eq!(output[i], residual[i], "output != residual at {}", i);
        }
        // routed_out should have non-zero values.
        let any_nonzero = routed_out.iter().any(|&v| v.abs() > 1e-6);
        assert!(any_nonzero, "routed_out should have non-zero values");
    }
}
