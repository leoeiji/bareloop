//! The first layer of an agent: a model plus a conversation history.
//!
//! # The concept
//!
//! A model is stateless: every request must carry the whole conversation, or
//! the model forgets what was said. An *agent*, in its simplest form, is the
//! piece of state that remembers for it. [`Agent::run`] appends the user's
//! message to the history, sends the history to the model, appends the reply,
//! and returns it. The next call therefore sees everything before it.
//!
//! This layer is one model round trip per [`run`](Agent::run). It offers no
//! tools yet: an assistant turn that asks for tools must be followed by the
//! tool results, and running tools is the job of the agent loop that will be
//! built on top of this struct.
//!
//! # Layout
//!
//! - [`Agent`]: the struct and its history.
//! - `config`: [`AgentConfig`], the settings fixed at construction.
//! - `error`: [`AgentError`].
//!
//! # Example
//!
//! ```no_run
//! use bareloop::agent::{Agent, AgentConfig};
//! use bareloop::model::providers::OpenAiCompatibleModel;
//!
//! # async fn demo() -> Result<(), bareloop::agent::AgentError> {
//! let model = OpenAiCompatibleModel::new("http://localhost:11434/v1", "llama3.2");
//! let mut agent = Agent::new(
//!     model,
//!     AgentConfig {
//!         system_prompt: Some("You are concise.".to_owned()),
//!         ..AgentConfig::default()
//!     },
//! );
//!
//! let reply = agent.run("What is the capital of France?").await?;
//! println!("{}", reply.message.text());
//! // The agent remembers the first turn, so "it" is understood.
//! let reply = agent.run("How many people live in it?").await?;
//! println!("{}", reply.message.text());
//! # Ok(())
//! # }
//! ```

mod config;
mod error;

pub use config::AgentConfig;
pub use error::AgentError;

use crate::model::{Completion, CompletionRequest, Message, Model};

/// A model together with the conversation so far.
#[derive(Debug)]
pub struct Agent<M: Model> {
    model: M,
    config: AgentConfig,
    /// Alternates user and assistant turns. Private and append-only through
    /// [`run`](Self::run), so it cannot be left in a shape providers reject.
    /// It never holds the system prompt, which lives in `config` and is put in
    /// front of the history for each request.
    history: Vec<Message>,
}

impl<M: Model> Agent<M> {
    /// Creates an agent with an empty history.
    pub fn new(model: M, config: AgentConfig) -> Self {
        Self {
            model,
            config,
            history: Vec::new(),
        }
    }

    /// The conversation so far, oldest first, without the system prompt.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Adds a user message to the conversation and returns the model's reply,
    /// which is also added to the history.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::Model`] if the model call fails. The history is
    /// then left exactly as it was before the call, so a failed turn can be
    /// retried without leaving two user messages in a row.
    pub async fn run(&mut self, input: impl Into<String>) -> Result<Completion, AgentError> {
        self.history.push(Message::user(input));
        let request = self.build_request();
        match self.model.complete(&request).await {
            Ok(completion) => {
                self.history.push(completion.message.clone().into());
                Ok(completion)
            }
            Err(error) => {
                self.history.pop();
                Err(error.into())
            }
        }
    }

    fn build_request(&self) -> CompletionRequest {
        let system = self.config.system_prompt.iter().map(Message::system);
        let messages = system.chain(self.history.iter().cloned()).collect();
        CompletionRequest {
            messages,
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            ..CompletionRequest::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use super::*;
    use crate::model::{AssistantMessage, FinishReason, ModelError};

    /// Replies from a fixed script and records every request it receives.
    struct ScriptedModel {
        replies: Mutex<VecDeque<Result<Completion, ModelError>>>,
        requests: Mutex<Vec<CompletionRequest>>,
    }

    impl ScriptedModel {
        fn new(replies: Vec<Result<Completion, ModelError>>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn saying(texts: &[&str]) -> Self {
            Self::new(texts.iter().map(|text| Ok(completion(text))).collect())
        }
    }

    impl Model for &ScriptedModel {
        async fn complete(&self, request: &CompletionRequest) -> Result<Completion, ModelError> {
            self.requests.lock().unwrap().push(request.clone());
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("script ran out of replies")
        }
    }

    fn completion(text: &str) -> Completion {
        Completion {
            message: AssistantMessage::from_text(text),
            finish_reason: FinishReason::Stop,
            usage: None,
        }
    }

    #[tokio::test]
    async fn run_appends_the_user_and_assistant_turns_to_the_history() {
        let model = ScriptedModel::saying(&["hello!"]);
        let mut agent = Agent::new(&model, AgentConfig::default());

        let reply = agent.run("hi").await.unwrap();

        assert_eq!(reply.message.text(), "hello!");
        assert_eq!(
            agent.history(),
            [Message::user("hi"), Message::assistant("hello!")]
        );
    }

    #[tokio::test]
    async fn second_run_sends_the_first_turn_to_the_model() {
        let model = ScriptedModel::saying(&["one", "two"]);
        let mut agent = Agent::new(&model, AgentConfig::default());

        agent.run("first").await.unwrap();
        agent.run("second").await.unwrap();

        let requests = model.requests.lock().unwrap();
        assert_eq!(
            requests[1].messages,
            [
                Message::user("first"),
                Message::assistant("one"),
                Message::user("second"),
            ]
        );
    }

    #[tokio::test]
    async fn system_prompt_leads_every_request_but_stays_out_of_the_history() {
        let model = ScriptedModel::saying(&["a", "b"]);
        let config = AgentConfig {
            system_prompt: Some("be brief".to_owned()),
            ..AgentConfig::default()
        };
        let mut agent = Agent::new(&model, config);

        agent.run("x").await.unwrap();
        agent.run("y").await.unwrap();

        let requests = model.requests.lock().unwrap();
        for request in requests.iter() {
            assert_eq!(request.messages[0], Message::system("be brief"));
        }
        assert_eq!(agent.history().len(), 4);
        assert!(
            agent
                .history()
                .iter()
                .all(|message| !matches!(message, Message::System { .. }))
        );
    }

    #[tokio::test]
    async fn sends_no_system_message_when_none_is_configured() {
        let model = ScriptedModel::saying(&["a"]);
        let mut agent = Agent::new(&model, AgentConfig::default());

        agent.run("x").await.unwrap();

        let requests = model.requests.lock().unwrap();
        assert_eq!(requests[0].messages, [Message::user("x")]);
    }

    #[tokio::test]
    async fn passes_sampling_options_to_the_request() {
        let model = ScriptedModel::saying(&["a"]);
        let config = AgentConfig {
            max_tokens: Some(64),
            temperature: Some(0.2),
            ..AgentConfig::default()
        };
        let mut agent = Agent::new(&model, config);

        agent.run("x").await.unwrap();

        let requests = model.requests.lock().unwrap();
        assert_eq!(requests[0].max_tokens, Some(64));
        assert_eq!(requests[0].temperature, Some(0.2));
        assert!(requests[0].tools.is_empty());
    }

    #[tokio::test]
    async fn failed_run_leaves_the_history_untouched_and_can_be_retried() {
        let model = ScriptedModel::new(vec![
            Ok(completion("ok")),
            Err(ModelError::NoChoices),
            Ok(completion("recovered")),
        ]);
        let mut agent = Agent::new(&model, AgentConfig::default());
        agent.run("first").await.unwrap();
        let before = agent.history().to_vec();

        let error = agent.run("second").await.unwrap_err();

        assert!(matches!(error, AgentError::Model(ModelError::NoChoices)));
        assert_eq!(agent.history(), before);

        agent.run("second").await.unwrap();
        let requests = model.requests.lock().unwrap();
        assert_eq!(
            requests[2].messages,
            [
                Message::user("first"),
                Message::assistant("ok"),
                Message::user("second"),
            ]
        );
    }
}
