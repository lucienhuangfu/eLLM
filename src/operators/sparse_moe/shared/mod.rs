// === operators/sparse_moe/shared/mod.rs ===
// Shared+routed fused MoE FFN operators — the production path. Each operator runs
// Phase A over the dense shared expert and Phase B over the routed experts in one
// schedule; `shared_intermediate_size == 0` skips Phase A and degenerates to
// routed-only, so the `Shared*` prefix names the fused path, not a shared-exclusive
// kernel.
// shared+routed 融合 MoE FFN 算子——生产路径。每个算子在一次调度内同时跑
// Phase A（稠密共享专家）与 Phase B（路由专家）；`shared_intermediate_size == 0`
// 时跳过 Phase A 退化为 routed-only。因此 `Shared*` 前缀指的是融合路径，
// 而不是"只算共享专家"。

pub mod down;
pub mod gate_up;
pub mod merge_add;

pub use down::SharedDown;
pub use gate_up::SharedGateUp;
pub use merge_add::SharedMergeAdd;
