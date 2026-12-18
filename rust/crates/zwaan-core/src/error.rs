use thiserror::Error;

pub type Result<T> = std::result::Result<T, ZwaanError>;

#[derive(Debug, Error)]
pub enum ZwaanError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid GGUF file: {0}")]
    InvalidGguf(String),

    #[error("invalid NPZ/NPY archive: {0}")]
    InvalidNpz(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("{0}")]
    MemoryBudget(String),

    #[error("validation error: {0}")]
    Validation(String),

    #[error("incompatible model or adapter: {0}")]
    Incompatible(String),

    #[error(transparent)]
    Engine(#[from] crate::engine::EngineError),
}
