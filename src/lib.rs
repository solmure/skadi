//! Skadi runs EmbeddingGemma 2 inference and reference checks.

#[cfg(any(feature = "boundaries", feature = "cpu", test))]
mod attention;
#[cfg(feature = "cpu")]
pub mod cpu;
pub mod fixtures;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(any(feature = "cpu", feature = "onnx"))]
mod inputs;
#[cfg(feature = "onnx")]
pub mod onnx;

#[cfg(feature = "cpu")]
pub use cpu::{Embedding, Engine};
#[cfg(feature = "cpu")]
pub use inputs::{Part, Request};
