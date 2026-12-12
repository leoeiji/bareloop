//! bareloop: AI engineering pieces built from first principles.
//!
//! The crate is a library; runnable demos live in `examples/`. Each module
//! implements one concept and documents it in its `//!` header:
//!
//! - [`model`]: talking to LLM providers through provider-neutral types.

#![forbid(unsafe_code)]

pub mod model;
