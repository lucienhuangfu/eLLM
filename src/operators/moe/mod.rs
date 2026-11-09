// === operators/moe/mod.rs ===
// MoE FFN operators: the shared route table plus the two compute paths.
// MoE FFN 算子：共享的路由表与两条计算路径。
//
// routing      : route table produced by the router and consumed by both paths.
// softmax_norm : router scoring (softmax + topk + normalize).
// topk_norm    : router scoring (topk + normalize, sigmoid family).
// sparse/      : routed-only operators (`Sparse*`), one expert batch per operator.
// shared/      : shared+routed fused operators (`Shared*`), the production path.

pub mod routing;
pub mod shared;
pub mod softmax_norm;
pub mod sparse;
pub mod topk_norm;

pub use routing::{compact_moe_enabled, MoeRouting};
pub use shared::{SharedDown, SharedGateUp, SharedMergeAdd};
pub use softmax_norm::MoeSoftmaxNorm;
pub use sparse::{SparseDown, SparseGateUp, SparseMergeAdd};
pub use topk_norm::MoeTopkNorm;

pub(crate) use routing::MoeTaskMeta;
