pub mod command;
pub mod config;
pub mod error;
pub mod gguf;
pub mod lora;
pub mod model_registry;
pub mod npz;
pub mod p3_profiles;
pub mod telemetry;
pub mod vram_planner;

pub use error::{ArgusError, Result};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
