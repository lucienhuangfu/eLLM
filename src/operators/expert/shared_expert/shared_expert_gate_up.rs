// === operators/expert/shared_expert/shared_expert_gate_up.rs ===
#![allow(non_snake_case)]

use std::marker::PhantomData;
use std::ops::{Add, Mul};
use std::sync::atomic::Ordering;

use crate::num_traits::Sigmoid;

use crate::operators::assign::assign;
use crate::operators::expert::expert_routing::ExpertRouting;
use crate::operators::send_sync_ptr::{ConstPtr, MutPtr};

// Variable naming used in this operator:
// - hidden / reduction over hidden: input hidden H columns reduced by gate/up GEMM.
// - inter / shared_inter: routed / shared intermediate size (the fused nonlin width).
// - token_id: input row; route_idx: compact row index in routed_nonlin.
// 本算子的变量命名约定：
// - hidden：gate/up GEMM 规约的输入 hidden H 列。
// - inter / shared_inter：routed / shared intermediate 大小（融合的 nonlin 宽度）。
// - token_id：输入行；route_idx：routed_nonlin 的 compact 行索引。

/// Shared expert + routed experts gate/up: dual GEMM + SiLU(gate)*up → nonlin buffers.
/// shared expert 与 routed experts 的 gate/up：双 GEMM + SiLU(gate)*up → nonlin 缓冲。
///
/// run() executes two phases in a fixed order:
///   Phase A (shared, dense): x[b] × shared_gate/up → SiLU·up → SHARED_NONLIN[b, Is].
///   Phase B (routed, sparse): x[token] × routed_gate/up → SiLU·up → ROUTED_NONLIN[route_idx, I].
/// run() 按固定顺序执行两阶段：
///   阶段 A（shared，稠密）：x[b] × shared gate/up → SiLU·up → SHARED_NONLIN[b, Is]。
///   阶段 B（routed，稀疏）：x[token] × routed gate/up → SiLU·up → ROUTED_NONLIN[route_idx, I]。
///
/// Weight layouts (NT, row = output dim, stride = reduction dim):
///   routed  gate/up [E][I,H] stride H.
///   shared  gate/up [Is,H]  stride H.
/// Compute is plain scalar Rust; no f16 / AVX-512 specialization yet.
#[derive(Clone)]
pub struct SharedExpertGateUp<T> {
    pub input_ptr: ConstPtr<T>, // Input hidden states: [B,H].

    // Routed gate/up weights (NT).
    pub gate_nt_ptr: ConstPtr<T>,
    pub up_nt_ptr: ConstPtr<T>,

    // Shared gate/up weights (NT).
    pub shared_gate_nt_ptr: ConstPtr<T>,
    pub shared_up_nt_ptr: ConstPtr<T>,

    pub routing: ExpertRouting<T>,

    pub routed_nonlin_ptr: MutPtr<T>, // Compact routed nonlin: [total_routes_cap, I].
    pub shared_nonlin_ptr: MutPtr<T>, // Shared nonlin: [B, Is].

    pub batch: usize,        // Token capacity.
    pub inter: usize,        // Routed intermediate size.
    pub shared_inter: usize, // Shared intermediate size (Is).
    pub hidden: usize,       // Hidden size.
    pub num_experts: usize,  // Expert count.
    pub num_topk: usize,
    pub decode_only_flag: bool,

    // === per-thread scratch for route enumeration ===
    routed_tokens_pool: Box<[usize]>,
    routed_stride: usize, // num_experts * capacity_per_expert

    _marker: PhantomData<T>,
}

impl<T> SharedExpertGateUp<T>
where
    T: Copy + Default,
{
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        input_ptr: *const T,          // [B,H]
        gate_nt_ptr: *const T,        // [E,I,H] NT
        up_nt_ptr: *const T,          // [E,I,H] NT
        shared_gate_nt_ptr: *const T, // [Is,H] NT
        shared_up_nt_ptr: *const T,   // [Is,H] NT
        routing: ExpertRouting<T>,
        routed_nonlin_ptr: *mut T, // [total_routes_cap, I]
        shared_nonlin_ptr: *mut T, // [B, Is]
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

        Self {
            input_ptr: ConstPtr { ptr: input_ptr },
            gate_nt_ptr: ConstPtr { ptr: gate_nt_ptr },
            up_nt_ptr: ConstPtr { ptr: up_nt_ptr },
            shared_gate_nt_ptr: ConstPtr {
                ptr: shared_gate_nt_ptr,
            },
            shared_up_nt_ptr: ConstPtr {
                ptr: shared_up_nt_ptr,
            },

            routing,
            routed_nonlin_ptr: MutPtr {
                ptr: routed_nonlin_ptr,
            },
            shared_nonlin_ptr: MutPtr {
                ptr: shared_nonlin_ptr,
            },

            batch,
            inter,
            shared_inter,
            hidden,
            num_experts,
            num_topk,
            decode_only_flag,

            routed_tokens_pool,
            routed_stride,

            _marker: PhantomData,
        }
    }
}

impl<T> SharedExpertGateUp<T>
where
    T: Copy + Add<Output = T> + Mul<Output = T> + Default + Sigmoid,
{
    /// Build the flat routed-route token list for this thread; returns (tokens, total_routes).
    #[inline]
    unsafe fn build_routes(
        &self,
        thread_id: usize,
        active_token_count: usize,
    ) -> (&[usize], usize) {
        let tokens_ptr = self
            .routed_tokens_pool
            .as_ptr()
            .wrapping_add(thread_id * self.routed_stride) as *mut usize;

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
                *tokens_ptr.add(count) = token_id;
                count += 1;
            }
        }

        (std::slice::from_raw_parts(tokens_ptr, count), count)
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

            let input_base = self.input_ptr.ptr;
            let hidden = self.hidden;

            /* ---------------- Phase A: shared expert gate/up (dense) ---------------- */
            if self.shared_inter > 0 {
                let sg_nt = self.shared_gate_nt_ptr.ptr; // [Is,H] stride H
                let su_nt = self.shared_up_nt_ptr.ptr; // [Is,H] stride H
                let shared_nonlin_base = self.shared_nonlin_ptr.ptr;
                let is = self.shared_inter;

                if let Some((task_begin, task_end)) =
                    assign(active_token_count, thread_num, thread_id)
                {
                    for token_id in task_begin..task_end {
                        let input_row = input_base.add(token_id * hidden);
                        let out_row = shared_nonlin_base.add(token_id * is);
                        for j in 0..is {
                            let gate_row = sg_nt.add(j * hidden);
                            let up_row = su_nt.add(j * hidden);
                            let mut gate = T::default();
                            let mut up = T::default();
                            for k in 0..hidden {
                                let xv = *input_row.add(k);
                                gate = gate + xv * *gate_row.add(k);
                                up = up + xv * *up_row.add(k);
                            }
                            *out_row.add(j) = gate * gate.sigmoid() * up;
                        }
                    }
                }
            }

            /* ---------------- Phase B: routed experts gate/up (sparse) ---------------- */
            let gate_nt_base = self.gate_nt_ptr.ptr; // [E,I,H] stride H
            let up_nt_base = self.up_nt_ptr.ptr; // [E,I,H] stride H
            let routed_nonlin_base = self.routed_nonlin_ptr.ptr;
            let inter = self.inter;
            let expert_gate_stride = inter * hidden;

            let (routed_tokens, total_routes) = self.build_routes(thread_id, active_token_count);

            if let Some((task_begin, task_end)) = assign(total_routes, thread_num, thread_id) {
                for route_idx in task_begin..task_end {
                    let token_id = routed_tokens[route_idx];

                    // Determine which expert owns this route.
                    // We need to reconstruct expert_id from the sequential route enumeration.
                    // Recompute: walk experts and count.
                    let expert_id = self.expert_for_route(route_idx, active_token_count);

                    let input_row = input_base.add(token_id * hidden);
                    let gate_e = gate_nt_base.add(expert_id * expert_gate_stride);
                    let up_e = up_nt_base.add(expert_id * expert_gate_stride);
                    let out_row = routed_nonlin_base.add(route_idx * inter);

                    for j in 0..inter {
                        let gate_row = gate_e.add(j * hidden);
                        let up_row = up_e.add(j * hidden);
                        let mut gate = T::default();
                        let mut up = T::default();
                        for k in 0..hidden {
                            let xv = *input_row.add(k);
                            gate = gate + xv * *gate_row.add(k);
                            up = up + xv * *up_row.add(k);
                        }
                        *out_row.add(j) = gate * gate.sigmoid() * up;
                    }
                }
            }
        }
    }

    /// Given a sequential route_idx (0-based across all experts), determine the expert_id.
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
        // Should not reach here if route_idx < total_routes.
        self.num_experts.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::expert::expert_routing::routing_from_dense;

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    const B: usize = 5;
    const H: usize = 16;
    const I: usize = 8;
    const IS: usize = 12;
    const E: usize = 2;
    const KTOP: usize = 2;

    fn run_and_verify(cpu_num: usize) {
        // Input x [B,H].
        let mut x = vec![0.0f32; B * H];
        for b in 0..B {
            for k in 0..H {
                x[b * H + k] = 0.01 * b as f32 + 0.002 * k as f32 - 0.03;
            }
        }

        // Routed gate/up NT [E,I,H].
        let mut gate_nt = vec![0.0f32; E * I * H];
        let mut up_nt = vec![0.0f32; E * I * H];
        for e in 0..E {
            for j in 0..I {
                for k in 0..H {
                    gate_nt[e * (I * H) + j * H + k] =
                        0.003 * e as f32 + 0.002 * j as f32 + 0.001 * k as f32 - 0.02;
                    up_nt[e * (I * H) + j * H + k] =
                        0.001 * e as f32 - 0.0015 * j as f32 + 0.002 * k as f32 + 0.01;
                }
            }
        }

        // Shared gate/up NT [IS,H].
        let mut sgate_nt = vec![0.0f32; IS * H];
        let mut sup_nt = vec![0.0f32; IS * H];
        for j in 0..IS {
            for k in 0..H {
                sgate_nt[j * H + k] = 0.002 * j as f32 + 0.001 * k as f32 - 0.01;
                sup_nt[j * H + k] = -0.001 * j as f32 + 0.002 * k as f32 + 0.005;
            }
        }

        // Routing: expert0 hits {0,1,2}, expert1 hits {2,3}; topk rows [0,1].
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

        // Output buffers.
        let routed_cap = B * KTOP; // total_route_capacity
        let mut routed_nonlin = vec![0.0f32; routed_cap * I];
        let mut shared_nonlin = vec![0.0f32; B * IS];

        unsafe {
            let routing =
                routing_from_dense(E, B, KTOP, indice.as_ptr(), score.as_ptr(), topk.as_ptr());
            let op = SharedExpertGateUp::<f32>::new(
                x.as_ptr(),
                gate_nt.as_ptr(),
                up_nt.as_ptr(),
                sgate_nt.as_ptr(),
                sup_nt.as_ptr(),
                routing,
                routed_nonlin.as_mut_ptr(),
                shared_nonlin.as_mut_ptr(),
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

        // Reference: shared nonlin.
        for b in 0..B {
            for j in 0..IS {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for k in 0..H {
                    g += x[b * H + k] * sgate_nt[j * H + k];
                    u += x[b * H + k] * sup_nt[j * H + k];
                }
                let expected = silu(g) * u;
                let got = shared_nonlin[b * IS + j];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "shared_nonlin mismatch b={} j={} got={} exp={}",
                    b,
                    j,
                    got,
                    expected
                );
            }
        }

        // Reference: routed nonlin (compact route order: expert0 tokens, then expert1 tokens).
        // expert0: tokens {0,1,2} → routes 0,1,2
        // expert1: tokens {2,3}   → routes 3,4
        let routed_expert_tokens: Vec<(usize, usize)> = vec![
            (0, 0),
            (0, 1),
            (0, 2), // expert 0
            (1, 2),
            (1, 3), // expert 1
        ];
        for (route_idx, &(expert_id, token_id)) in routed_expert_tokens.iter().enumerate() {
            for j in 0..I {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for k in 0..H {
                    g += x[token_id * H + k] * gate_nt[expert_id * (I * H) + j * H + k];
                    u += x[token_id * H + k] * up_nt[expert_id * (I * H) + j * H + k];
                }
                let expected = silu(g) * u;
                let got = routed_nonlin[route_idx * I + j];
                assert!(
                    (got - expected).abs() < 1e-4,
                    "routed_nonlin mismatch route={} j={} got={} exp={}",
                    route_idx,
                    j,
                    got,
                    expected
                );
            }
        }
    }

    #[test]
    fn test_gate_up_single_thread() {
        run_and_verify(1);
    }

    #[test]
    fn test_gate_up_multithread() {
        run_and_verify(4);
    }

    #[test]
    fn test_gate_up_shared_inter_zero_skips_phase_a() {
        // routed-only: shared_inter == 0, Phase A skipped.
        let mut x = vec![0.0f32; B * H];
        for b in 0..B {
            for k in 0..H {
                x[b * H + k] = 0.01 * b as f32 + 0.002 * k as f32;
            }
        }
        let gate_nt = vec![0.002f32; E * I * H];
        let up_nt = vec![0.001f32; E * I * H];
        let mut indice = vec![false; E * B];
        let score = vec![1.0f32; E * B];
        let mut topk = vec![0usize; B * KTOP];
        for b in 0..B {
            topk[b * KTOP + 0] = 0;
            topk[b * KTOP + 1] = 1;
            indice[0 * B + b] = true;
            indice[1 * B + b] = true;
        }
        let routed_cap = B * KTOP;
        let mut routed_nonlin = vec![0.0f32; routed_cap * I];
        let mut shared_nonlin = vec![-999.0f32; B * 1]; // dummy, must not be written

        unsafe {
            let routing =
                routing_from_dense(E, B, KTOP, indice.as_ptr(), score.as_ptr(), topk.as_ptr());
            let null: *const f32 = std::ptr::null();
            let op = SharedExpertGateUp::<f32>::new(
                x.as_ptr(),
                gate_nt.as_ptr(),
                up_nt.as_ptr(),
                null,
                null,
                routing,
                routed_nonlin.as_mut_ptr(),
                shared_nonlin.as_mut_ptr(),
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

        // shared_nonlin must remain untouched (all -999).
        for v in &shared_nonlin {
            assert_eq!(*v, -999.0f32, "shared_nonlin written when shared_inter==0");
        }
    }
}
