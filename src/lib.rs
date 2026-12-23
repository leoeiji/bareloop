//! bareloop: AI engineering pieces built from first principles.
//!
//! The crate is a library; live integration tests live in `tests/`. Each module
//! implements one concept and documents it in its `//!` header:
//!
//! - [`model`]: talking to LLM providers through provider-neutral types.
//! - [`agent`]: a model plus the conversation history it needs to remember.
//! - [`tool`]: the actions a model can ask an agent to perform.

#![forbid(unsafe_code)]

pub mod agent;
pub mod model;
pub mod tool;
