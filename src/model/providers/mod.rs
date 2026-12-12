//! Adapters for concrete model providers.
//!
//! Each submodule translates the neutral types in [`model`](super) to one
//! provider's wire format and back, and implements [`Model`](super::Model).
//!
//! - [`openai_compatible`]: any OpenAI-style Chat Completions server (OpenAI,
//!   Ollama, vLLM, ...).

pub mod openai_compatible;
