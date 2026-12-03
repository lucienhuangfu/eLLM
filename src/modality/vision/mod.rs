//! Qwen3.5 vision encoder stack (consumes the feature module's pixel_values).
//! Thin declaration layer; variants stay private and re-export their pub items.

mod executor;
mod model;
mod patch_embed;
mod plan;
mod processor;
mod rotary;

pub use executor::{VisionExecutor, VisionOutput};
pub use model::VisionModel;
pub use patch_embed::PatchEmbed;
pub use plan::{plan_batch, VisionPlan};
pub use processor::VisionProcessor;
pub use rotary::VisionRotary;
