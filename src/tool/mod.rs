//! Tools: the actions an agent can take.
//!
//! # The concept
//!
//! The [`model`](crate::model) layer lets a model *ask* for a tool to run; it
//! never runs anything. This module is the other half: what a tool *is* in
//! code, and how a request from the model is matched to one.
//!
//! A [`Tool`] has two parts, mirroring what the model needs:
//!
//! - a [`ToolDefinition`]: the name, description and JSON Schema the model
//!   reads to decide when and how to call it;
//! - an async [`call`](Tool::call) that does the work and returns text.
//!
//! Tools return *text* because that is all a model can read. Failures are
//! text too: a [`ToolError`] is shown to the model as the tool's result so it
//! can correct itself (wrong arguments, a missing file, ...) instead of
//! ending the run.
//!
//! A [`ToolRegistry`] holds the tools an agent may use. It turns each
//! [`ToolCall`](crate::model::ToolCall) into the
//! [`Message::Tool`](crate::model::Message::Tool) that answers it, and it
//! never fails while doing so: unknown tools and bad arguments become error
//! results as well.
//!
//! # Layout
//!
//! - [`Tool`]: the trait every tool implements.
//! - `error`: [`ToolError`] and [`RegistryError`].
//! - `arguments`: [`parse_arguments`], to read arguments into a typed value.
//! - `registry`: [`ToolRegistry`].
//!
//! # Example
//!
//! ```no_run
//! use bareloop::model::{Message, ToolArguments, ToolCall, ToolDefinition};
//! use bareloop::tool::{Tool, ToolFuture, ToolRegistry, parse_arguments};
//! use serde::Deserialize;
//! use serde_json::{Map, Value, json};
//!
//! struct Add;
//!
//! #[derive(Deserialize)]
//! struct AddInput {
//!     a: i64,
//!     b: i64,
//! }
//!
//! impl Tool for Add {
//!     fn definition(&self) -> ToolDefinition {
//!         ToolDefinition {
//!             name: "add".to_owned(),
//!             description: "Adds two integers and returns the sum".to_owned(),
//!             parameters: json!({
//!                 "type": "object",
//!                 "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
//!                 "required": ["a", "b"],
//!             }),
//!         }
//!     }
//!
//!     fn call(&self, arguments: Map<String, Value>) -> ToolFuture<'_> {
//!         Box::pin(async move {
//!             let AddInput { a, b } = parse_arguments(arguments)?;
//!             Ok((a + b).to_string())
//!         })
//!     }
//! }
//!
//! # async fn demo() -> Result<(), bareloop::tool::RegistryError> {
//! let mut registry = ToolRegistry::new();
//! registry.register(Add)?;
//!
//! let call = ToolCall {
//!     id: "call_1".to_owned(),
//!     name: "add".to_owned(),
//!     arguments: ToolArguments::parse(r#"{"a": 1, "b": 2}"#),
//! };
//! assert_eq!(registry.execute(&call).await, Message::tool("call_1", "3"));
//! # Ok(())
//! # }
//! ```

mod arguments;
mod error;
mod registry;

pub use arguments::parse_arguments;
pub use error::{RegistryError, ToolError};
pub use registry::ToolRegistry;

use std::future::Future;
use std::pin::Pin;

use serde_json::{Map, Value};

use crate::model::ToolDefinition;

/// The future returned by [`Tool::call`].
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send + 'a>>;

/// An action the model can ask an agent to perform.
///
/// Unlike [`Model`](crate::model::Model), this trait must be object-safe: a
/// [`ToolRegistry`] stores tools of different types side by side. That rules
/// out `async fn` and `impl Future` in the signature, so [`call`](Self::call)
/// returns a boxed future. Implementations wrap their body in `Box::pin(async
/// move { .. })`. This costs one allocation per call and saves a dependency.
pub trait Tool: Send + Sync {
    /// What the model is told about this tool. The name must be unique within
    /// a [`ToolRegistry`].
    fn definition(&self) -> ToolDefinition;

    /// Runs the tool with the arguments the model wrote.
    ///
    /// The arguments are a well-formed JSON object but are not checked against
    /// the schema; use [`parse_arguments`] to read them into a typed value.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolError`] whose message is shown to the model as the
    /// tool's result.
    fn call(&self, arguments: Map<String, Value>) -> ToolFuture<'_>;
}
