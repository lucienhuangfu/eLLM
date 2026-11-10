use std::ops::{AddAssign, Neg, Sub};
use std::sync::atomic::AtomicUsize;

use crate::kernel::common::matmul_params::MatMulParams;
use crate::mem_mgr::mem_pool::GlobalMemPool;
use crate::num_traits::NegInfinity;
use crate::num_traits::{Exp, Sigmoid, Sqrt};
use crate::operators::operator::Operator;
use crate::operators::routing::{MatMulSigmoid, MoeSoftmaxNorm, MoeTopkNorm, TopKSoftmax};
use crate::operators::sparse_moe::routing::{compact_moe_enabled, MoeRouting};
use crate::operators::sparse_moe::{
    NonSharedDown, NonSharedGateUp, NonSharedMergeAdd, SharedDown, SharedGateUp, SharedMergeAdd,
};

use super::{GlobalOperatorQueue, Tensor};

impl<T> Tensor<T>
where
    T: Copy
        + PartialOrd
        + Default
        + Sub<Output = T>
        + Neg<Output = T>
        + Exp
        + NegInfinity
        + Sigmoid
        + Sqrt
        + AddAssign
        + GlobalMemPool
        + GlobalOperatorQueue,
{
    pub fn non_shared_merge_add(
        &self,
        residual: &Tensor<T>,
        routing: MoeRouting<T>,
        decode_only_flag: bool,
        scope_name: String,
    ) -> Self {
        let output_shape = residual.shape.clone();

        let output_tensor = Self::output_tensor(output_shape, &scope_name);

        let operator = Operator::NonSharedMergeAdd(NonSharedMergeAdd::new(
            self.data,
            residual.data,
            routing,
            output_tensor.data,
            1,
            self.row_count(),
            routing.num_experts,
            self.shape[1],
            self.last_dim(),
            false,
            decode_only_flag,
        ));

        Self::enqueue(operator);
        output_tensor
    }

    pub fn non_shared_down(
        &self,
        down_weights: &Tensor<T>,
        routing: MoeRouting<T>,
        num_experts_per_tok: usize,
        params: MatMulParams,
        decode_only_flag: bool,
        scope_name: String,
    ) -> Self {
        // down_weights [num_experts, hidden_size, intermediate_size]
        // output [batch_size, num_experts_per_token, hidden_size]
        let token_count = routing.num_tokens;
        let output_shape = vec![token_count, num_experts_per_tok, down_weights.shape[1]];

        let output_tensor = Self::output_tensor(output_shape, &scope_name);

        let operator = Operator::NonSharedDown(unsafe {
            NonSharedDown::new(
                self.data,
                down_weights.data,
                routing,
                output_tensor.data,
                down_weights.shape[0],
                token_count,
                down_weights.shape[2],
                down_weights.shape[1],
                num_experts_per_tok,
                params,
                decode_only_flag,
            )
        });

        T::with_global(|pool| pool.remove(&down_weights.tensor_name));

        Self::enqueue(operator);
        output_tensor
    }

    pub fn non_shared_gate_up(
        &self,
        gate_weights: &Tensor<T>,
        up_weights: &Tensor<T>,
        routing: MoeRouting<T>,
        params: MatMulParams,
        decode_only_flag: bool,
        scope_name: String,
    ) -> Self
    where
        T: Send + 'static,
    {
        // gate_weights [num_experts, intermediate_size, hidden_size]
        // Fixed layout: [num_experts, batch_size, intermediate_size].
        // Compact layout: [batch_size * top_k, intermediate_size].
        let token_count = self.row_count();
        let hidden_size = self.last_dim();
        let compact_moe = compact_moe_enabled();
        let output_shape = if compact_moe {
            vec![token_count * routing.num_topk, gate_weights.shape[1]]
        } else {
            vec![gate_weights.shape[0], token_count, gate_weights.shape[1]]
        };

        let output_tensor = Self::output_tensor(output_shape, &scope_name);

        let operator = Operator::NonSharedGateUp(unsafe {
            NonSharedGateUp::new(
                self.data,
                gate_weights.data,
                up_weights.data,
                routing,
                output_tensor.data,
                token_count,
                gate_weights.shape[1],
                hidden_size,
                gate_weights.shape[0],
                params.a_row_step_macro,
                params.b_row_step_macro,
                params.column_step_macro,
                params.a_row_step_micro,
                params.b_row_step_micro,
                decode_only_flag,
            )
        });

        // Packed copies live in NonSharedGateUp; free originals.
        T::with_global(|pool| {
            pool.remove(&gate_weights.tensor_name);
            pool.remove(&up_weights.tensor_name);
        });

        Self::enqueue(operator);
        output_tensor
    }
}

// Unified shared+routed MoE-FFN path: two operators (gate/up+SiLU then down)
// followed by the shared merge-add. `shared_intermediate_size == 0` degenerates to routed-only.
// 统一 shared+routed MoE-FFN 路径：两算子（gate/up+SiLU 再 down）后接 shared
// merge-add。`shared_intermediate_size == 0` 退化为 routed-only。
impl<T> Tensor<T>
where
    T: Copy
        + PartialOrd
        + Default
        + Sub<Output = T>
        + Neg<Output = T>
        + Exp
        + NegInfinity
        + Sigmoid
        + Sqrt
        + AddAssign
        + GlobalMemPool
        + GlobalOperatorQueue,
{
    /// Split gate/up+SiLU and down into two operators, connected by compact nonlin buffers.
    /// Returns routed `[token, K, H]` and the final output block `[token, H]`. `SharedDown` Phase A
    /// writes the base (residual + gated shared) directly into the output block, which `SharedMergeAdd`
    /// aliases by name. When `shared_inter == 0` the shared weights are `None` (null pointers, never
    /// read) and Phase A degenerates to `output = residual` → routed-only.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_mlp_fused(
        &self,
        gate_weights: &Tensor<T>,                      // [E, I, H]
        up_weights: &Tensor<T>,                        // [E, I, H]
        down_weights: &Tensor<T>,                      // [E, H, I]
        shared_gate_weights: Option<&Tensor<T>>,       // [Is, H]
        shared_up_weights: Option<&Tensor<T>>,         // [Is, H]
        shared_down_weights: Option<&Tensor<T>>,       // [H, Is]
        shared_expert_gate_weight: Option<&Tensor<T>>, // [H] shared gate weight (moved from merge)
        residual: &Tensor<T>,                          // [token, H] residual rows
        routing: MoeRouting<T>,
        num_experts_per_tok: usize,
        shared_inter: usize,
        decode_only_flag: bool,
        routed_scope_name: String,
        output_scope_name: String,
    ) -> (Self, Self) {
        let token_count = self.row_count();
        let hidden_size = self.last_dim();
        let inter = gate_weights.shape[1];
        let num_experts = gate_weights.shape[0];

        let routed_shape = vec![token_count, num_experts_per_tok, hidden_size];
        let output_shape = vec![token_count, hidden_size];
        let routed_tensor = Self::output_tensor(routed_shape, &routed_scope_name);
        // Shared base is written straight into the final output block, aliased by name with the
        // merge operator's output (same scope → same MemPool block).
        let output_tensor = Self::output_tensor(output_shape, &output_scope_name);

        // Allocate intermediate nonlin buffers (compact layout for routed).
        let routed_nonlin_cap = routing.total_route_capacity();
        let routed_nonlin = Self::from_mem_pool(
            vec![routed_nonlin_cap, inter],
            format!("{routed_scope_name}.nonlin"),
        );
        let shared_nonlin = if shared_inter > 0 {
            Self::from_mem_pool(
                vec![token_count, shared_inter],
                format!("{output_scope_name}.nonlin"),
            )
        } else {
            // Dummy 1-element tensor for routed-only (never read).
            Self::from_mem_pool(vec![1], format!("{output_scope_name}.nonlin_dummy"))
        };

        let null_ptr: *const T = std::ptr::null();

        // Enqueue SharedGateUp.
        let gate_up_op = Operator::SharedGateUp(unsafe {
            SharedGateUp::new(
                self.data,
                gate_weights.data,
                up_weights.data,
                shared_gate_weights
                    .map(|t| t.data as *const T)
                    .unwrap_or(null_ptr),
                shared_up_weights
                    .map(|t| t.data as *const T)
                    .unwrap_or(null_ptr),
                routing,
                routed_nonlin.data,
                shared_nonlin.data,
                token_count,
                inter,
                shared_inter,
                hidden_size,
                num_experts,
                num_experts_per_tok,
                decode_only_flag,
            )
        });
        Self::enqueue(gate_up_op);

        // Enqueue SharedDown: Phase A writes base (residual + gated shared) into the output block,
        // Phase B writes routed [token,K,H]. Gate/residual/input_hidden are read here (moved from merge).
        let down_op = Operator::SharedDown(unsafe {
            SharedDown::new(
                routed_nonlin.data,
                shared_nonlin.data,
                down_weights.data,
                shared_down_weights
                    .map(|t| t.data as *const T)
                    .unwrap_or(null_ptr),
                self.data, // input_hidden x [token,H]
                shared_expert_gate_weight
                    .map(|t| t.data as *const T)
                    .unwrap_or(null_ptr),
                residual.data, // residual [token,H]
                routing,
                routed_tensor.data,
                output_tensor.data,
                token_count,
                inter,
                shared_inter,
                hidden_size,
                num_experts,
                num_experts_per_tok,
                decode_only_flag,
            )
        });
        Self::enqueue(down_op);

        (routed_tensor, output_tensor)
    }

    /// Pure routed accumulator: adds routed slots onto the base that `SharedDown` Phase A already
    /// wrote into the output block. The output block is requested under the same scope name as the
    /// down output, so `MemPool` aliases the very same buffer.
    /// 纯 routed 累加器：在 `SharedDown` 阶段 A 已写入输出块的基址上累加 routed slot。输出块以与
    /// down 输出相同的 scope 名申请，内存池据此复用同一缓冲。
    pub fn moe_merge_add_fused(&self, decode_only_flag: bool, final_output_scope: String) -> Self {
        // `self` is the routed tensor [token, K, H].
        let token_count = self.shape[0];
        let num_experts_per_token = self.shape[1];
        let hidden_size = self.last_dim();

        // Same name as the down output → same MemPool block (holds the residual+gated-shared base).
        let output_shape = vec![token_count, hidden_size];
        let output_tensor = Self::output_tensor(output_shape, &final_output_scope);

        let operator = Operator::SharedMergeAdd(SharedMergeAdd::new(
            self.data,
            output_tensor.data,
            num_experts_per_token,
            hidden_size,
            token_count,
            decode_only_flag,
        ));

        Self::enqueue(operator);
        output_tensor
    }
}

use super::storage::leaked_aligned_ptr;
use crate::mem_mgr::allocator::AlignedBox;

impl<T> Tensor<T>
where
    T: Copy
        + PartialOrd
        + Default
        + Sub<Output = T>
        + Neg<Output = T>
        + Exp
        + NegInfinity
        + Sigmoid
        + Sqrt
        + AddAssign
        + GlobalMemPool
        + GlobalOperatorQueue,
{
    pub fn softmax_norm(
        &self,
        num_experts: usize,
        num_experts_per_tok: usize,
        decode_only_flag: bool,
        _scope_name: String,
    ) -> MoeRouting<T> {
        let token_count = self.row_count();
        let routing =
            unsafe { Self::allocate_moe_routing(num_experts, token_count, num_experts_per_tok) };

        let operator = Operator::MoeSoftmaxNorm(MoeSoftmaxNorm::new(
            self.data,
            routing,
            token_count,
            num_experts,
            num_experts_per_tok,
            decode_only_flag,
        ));
        Self::enqueue(operator);
        routing
    }

    pub fn sigmoid_gate(
        &self,
        gate_weight: &Tensor<T>,
        bias_tensor: Option<&Tensor<T>>,
        decode_only_flag: bool,
        scope_name: String,
    ) -> Self {
        if let Some(bias_tensor) = bias_tensor {
            assert_eq!(
                bias_tensor.shape,
                vec![gate_weight.shape[0]],
                "sigmoid_gate bias shape mismatch"
            );
        }

        let token_count = self.row_count();
        let hidden_size = self.last_dim();
        let output_shape = vec![token_count, gate_weight.shape[0]];
        let output_tensor = Self::output_tensor(output_shape, &scope_name);

        let params = MatMulParams {
            a_row_step_macro: 3,
            b_row_step_macro: 128,
            column_step_macro: 64,
            a_row_step_micro: 3,
            b_row_step_micro: 32,
        };
        let operator = Operator::MatMulSigmoid(unsafe {
            MatMulSigmoid::new(
                self.data,
                gate_weight.data,
                bias_tensor.map(|tensor| tensor.data as *const T),
                output_tensor.data,
                params,
                token_count,
                gate_weight.shape[0],
                hidden_size,
                bias_tensor.is_some(),
                decode_only_flag,
                gate_weight.tensor_name.clone(),
            )
        });

        Self::enqueue(operator);
        output_tensor
    }

    pub fn topk_norm(
        &self,
        num_experts: usize,
        num_experts_per_tok: usize,
        decode_only_flag: bool,
        _scope_name: String,
    ) -> MoeRouting<T> {
        let token_count = self.row_count();
        let routing =
            unsafe { Self::allocate_moe_routing(num_experts, token_count, num_experts_per_tok) };

        let operator = Operator::MoeTopkNorm(MoeTopkNorm::new(
            self.data,
            routing,
            token_count,
            num_experts,
            num_experts_per_tok,
            decode_only_flag,
        ));
        Self::enqueue(operator);
        routing
    }

    unsafe fn allocate_moe_routing(
        num_experts: usize,
        num_tokens: usize,
        num_topk: usize,
    ) -> MoeRouting<T> {
        let mut expert_counts_box = AlignedBox::<AtomicUsize>::allocate(num_experts);
        let expert_counts = expert_counts_box.as_mut_ptr();
        std::mem::forget(expert_counts_box);
        for e in 0..num_experts {
            std::ptr::write(expert_counts.add(e), AtomicUsize::new(0));
        }

        // Keep B*K capacity because the current Top-K implementation may emit
        // repeated expert ids for a token. Reducing this to B corrupts the
        // adjacent routing buffers on real model output.
        let capacity_per_expert = num_tokens * num_topk;
        let mut index_tensor = AlignedBox::allocate_zero(num_experts * capacity_per_expert);
        let index_tensor = {
            let ptr = index_tensor.as_mut_ptr();
            std::mem::forget(index_tensor);
            ptr
        };
        let mut score_tensor = AlignedBox::allocate_zero(num_experts * capacity_per_expert);
        let score_tensor = {
            let ptr = score_tensor.as_mut_ptr();
            std::mem::forget(score_tensor);
            ptr
        };
        let mut topk_indices = AlignedBox::allocate_zero(num_tokens * num_topk);
        let topk_indices = {
            let ptr = topk_indices.as_mut_ptr();
            std::mem::forget(topk_indices);
            ptr
        };
        MoeRouting {
            expert_counts: crate::operators::send_sync_ptr::MutPtr { ptr: expert_counts },
            index_tensor: crate::operators::send_sync_ptr::MutPtr { ptr: index_tensor },
            score_tensor: crate::operators::send_sync_ptr::MutPtr { ptr: score_tensor },
            topk_indices: crate::operators::send_sync_ptr::MutPtr { ptr: topk_indices },
            num_experts,
            num_tokens,
            num_topk,
            capacity_per_expert,
        }
    }

    pub fn topk_softmax(
        &self,
        indices_ptr: *const usize,
        output_sequences: *mut usize,
        batch_temperature: *mut T,
        sequence_stride: usize,
        input_top_k: usize,
        num_topk: usize,
        top_p: T,
        min_p: T,
        do_sample: bool,
        eos_ids: Vec<usize>,
        scope_name: String,
    ) -> (*const usize, Self) {
        let input_thread_capacity = self.shape[1].checked_div(input_top_k).unwrap_or(0).max(1);
        let output_shape = vec![self.shape[0], num_topk];
        let indice_ptr = leaked_aligned_ptr(output_shape.iter().product(), 0usize);

        let value_tensor =
            Self::from_mem_pool(output_shape, format!("{}.output_value.output", scope_name));

        let operator = Operator::TopKSoftmax(
            TopKSoftmax::with_sampling(
                indices_ptr,
                self.data,
                indice_ptr,
                value_tensor.data,
                output_sequences,
                batch_temperature,
                sequence_stride,
                input_top_k,
                num_topk,
                top_p,
                min_p,
                do_sample,
                eos_ids,
            )
            .with_input_thread_capacity(input_thread_capacity),
        );

        Self::enqueue(operator);
        (indice_ptr, value_tensor)
    }
}
