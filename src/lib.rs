#![feature(f16)]
#![feature(f32_from_f16)]
#![feature(stdarch_x86_avx512_f16)]
#![feature(x86_amx_intrinsics)]
#![feature(min_specialization)]
#![feature(sync_unsafe_cell)]

pub mod config;
pub mod dspark;
pub mod feature;
pub mod kernel;
pub mod mem_mgr;
pub mod modality;
pub mod num_traits;
pub mod operators;
pub mod runtime;
pub mod serving;
pub mod tensor;
pub mod transformer;
