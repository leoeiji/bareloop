//! Adapters for concrete model providers.
//!
//! Each submodule translates the neutral types in [`model`](super) to one
//! provider's wire format and back, and implements [`Model`](super::Model).
//! The adapters are re-exported here, so callers write
//! `providers::OpenAiCompatibleModel` and never name the submodule.
//!
//! - `openai_compatible`: any OpenAI-style Chat Completions server (OpenAI,
//!   Ollama, vLLM, ...), as [`OpenAiCompatibleModel`].

mod openai_compatible;
mod sse;

pub use openai_compatible::OpenAiCompatibleModel;
