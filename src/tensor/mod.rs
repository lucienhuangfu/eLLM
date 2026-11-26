mod matmul;
mod moe;
mod ops;
mod queue;
mod shape;
mod storage;

#[cfg(test)]
mod tests;

pub use queue::GlobalOperatorQueue;
pub use shape::{get_aligned_strides, get_broadcast_shape, get_strides};
pub use storage::Tensor;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AmxProjections {
    Disabled,
    Mixed,
    All,
}

impl AmxProjections {
    fn configured() -> Self {
        if !std::is_x86_feature_detected!("amx-fp16") {
            return Self::Disabled;
        }
        match std::env::var_os("ELLM_AMX_PROJECTIONS") {
            None => Self::Mixed,
            Some(value) if value == "1" => Self::Mixed,
            Some(value) if value == "all" => Self::All,
            _ => Self::Disabled,
        }
    }
}
