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
//! Everything above this layer (agents, evaluation, ...) depends only on the
//! [`Model`] trait, so swapping providers, or using a fake in tests, never
//! touches that code.
//!
//! # Layout
//!
//! - `types`: the neutral vocabulary.
//! - `error`: [`ModelError`], shared by all adapters.
//! - [`openai_compatible`]: an adapter for any OpenAI-style Chat Completions
//!   server (OpenAI, Ollama, vLLM, ...).
//!
//! Adapters keep the translation in pure functions (build the request body,
//! interpret the response) so it can be tested without the network.

mod error;
pub mod openai_compatible;
mod types;

pub use error::ModelError;
pub use types::{Completion, CompletionRequest, FinishReason, Message, Role, Usage};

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
            let last = request.messages.last().map_or("", |m| m.content.as_str());
            Ok(Completion {
                message: Message::assistant(last.to_uppercase()),
                finish_reason: FinishReason::Stop,
                usage: None,
            })
        }
    }

    /// Code written against the trait, like an agent loop will be.
    async fn ask(model: &impl Model, prompt: &str) -> Result<String, ModelError> {
        let request = CompletionRequest::new(vec![Message::user(prompt)]);
        Ok(model.complete(&request).await?.message.content)
    }

    #[tokio::test]
    async fn lets_callers_use_any_model_through_the_trait() {
        let reply = ask(&ShoutingModel, "hello").await.unwrap();
        assert_eq!(reply, "HELLO");
    }
}
