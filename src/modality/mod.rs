//! Modality backbones: family-agnostic text model and the Qwen3.5 vision stack.
//! Thin declaration layer; variants stay private and re-export their pub items.

mod text_model;
pub mod vision;

pub use text_model::TextModel;
