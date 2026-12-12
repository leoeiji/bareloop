//! Model adapters.
//!
//! # The concept
//!
//! An LLM provider is, at its core, a function from a conversation to the next
//! message. Providers disagree on URLs, authentication and JSON shapes, but the
//! idea is the same, so we define one provider-neutral vocabulary here
//! ([`Message`], [`CompletionRequest`], [`Completion`]) and let each adapter
//! translate to and from its provider's wire format.
//!
//! Models can also ask for *tools* to be run (see the `tool` module docs for
//! the idea). This layer only carries those requests and their results; it
//! never runs a tool. Deciding whether to run it and call the model again is
//! the job of whatever sits above, such as an agent loop.
//!
//! Everything above this layer (agents, evaluation, ...) depends only on the
//! [`Model`] trait, so swapping providers, or using a fake in tests, never
//! touches that code.
//!
//! # Layout
//!
//! - `types`: the neutral vocabulary.
//! - `tool`: tool definitions and tool calls.
//! - `tool_arguments`: parsing the arguments a model wrote for a tool call.
//! - `error`: [`ModelError`], shared by all adapters.
//! - [`providers`]: adapters for concrete providers, such as
//!   `providers::OpenAiCompatibleModel` for any OpenAI-style Chat Completions
//!   server (OpenAI, Ollama, vLLM, ...).
//!
//! Adapters keep the translation in pure functions (build the request body,
//! interpret the response) so it can be tested without the network.

mod error;
pub mod providers;
mod tool;
mod tool_arguments;
mod types;

pub use error::ModelError;
pub use tool::{ToolCall, ToolDefinition};
pub use tool_arguments::ToolArguments;
pub use types::{AssistantMessage, Completion, CompletionRequest, FinishReason, Message, Usage};

use std::future::Future;

/// A language model that can continue a conversation.
///
/// The method returns `impl Future` instead of using `async fn` so the future
/// is declared `Send`, which lets callers use implementors from spawned tasks.
/// The price is that the trait is not object-safe: take `impl Model` or a
/// generic `M: Model` rather than `Box<dyn Model>`.
pub trait Model {
    /// Sends the conversation to the model and returns its reply.
    ///
    /// # Errors
    ///
    /// Returns a [`ModelError`] if the request cannot be sent, the provider
    /// rejects it, or the response cannot be understood.
    fn complete(
        &self,
        request: &CompletionRequest,
    ) -> impl Future<Output = Result<Completion, ModelError>> + Send;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test double: answers with the last message it was given, shouted.
    struct ShoutingModel;

    impl Model for ShoutingModel {
        async fn complete(&self, request: &CompletionRequest) -> Result<Completion, ModelError> {
            let last = request.messages.last().and_then(Message::content);
            Ok(Completion {
                message: AssistantMessage::from_text(last.unwrap_or_default().to_uppercase()),
                finish_reason: FinishReason::Stop,
                usage: None,
            })
        }
    }

    /// Code written against the trait, like an agent loop will be.
    async fn ask(model: &impl Model, prompt: &str) -> Result<String, ModelError> {
        let request = CompletionRequest::new(vec![Message::user(prompt)]);
        Ok(model.complete(&request).await?.message.text().to_owned())
    }

    #[tokio::test]
    async fn lets_callers_use_any_model_through_the_trait() {
        let reply = ask(&ShoutingModel, "hello").await.unwrap();
        assert_eq!(reply, "HELLO");
    }
}
