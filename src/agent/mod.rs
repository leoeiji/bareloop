//! An agent: a model, a conversation history and, optionally, tools.
//!
//! # The concept
//!
//! A model is stateless: every request must carry the whole conversation, or
//! the model forgets what was said. An *agent*, in its simplest form, is the
//! piece of state that remembers for it. [`Agent::run`] appends the user's
//! message to the history, sends the history to the model, appends the reply,
//! and returns it. The next call therefore sees everything before it.
//!
//! # The loop
//!
//! Give the agent [tools](crate::tool) and one `run` can take several model
//! calls. The model may answer with tool calls instead of text; the agent then
//! runs them, appends their results to the history, and calls the model again
//! so it can read what happened. The loop ends when the model replies without
//! asking for a tool. This is the *agent loop* (often called ReAct, after
//! [Yao et al., 2022]): reason, act, observe, repeat.
//!
//! Two limits keep it safe. [`AgentConfig::max_iterations`] bounds the number
//! of model calls per `run`. And a mistake by the model (unknown tool, bad
//! arguments, a failing tool) never ends the run: it becomes a tool result the
//! model can react to, see [`ToolRegistry::execute`].
//!
//! [Yao et al., 2022]: https://arxiv.org/abs/2210.03629
//!
//! # Layout
//!
//! - [`Agent`]: the struct, its history and the loop.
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
//!
//! To let it act, register tools and attach them with [`Agent::with_tools`]:
//!
//! ```no_run
//! # use bareloop::agent::{Agent, AgentConfig};
//! # use bareloop::model::providers::OpenAiCompatibleModel;
//! use bareloop::tool::ToolRegistry;
//!
//! # async fn demo() -> Result<(), bareloop::agent::AgentError> {
//! # let model = OpenAiCompatibleModel::new("http://localhost:11434/v1", "llama3.2");
//! let mut tools = ToolRegistry::new();
//! // tools.register(MyTool)?;
//! let mut agent = Agent::new(model, AgentConfig::default()).with_tools(tools);
//! agent.run("Use your tools to answer this.").await?;
//! # Ok(())
//! # }
//! ```

mod config;
mod error;

pub use config::AgentConfig;
pub use error::AgentError;

use crate::model::{Completion, CompletionRequest, Message, Model};
use crate::tool::ToolRegistry;

/// A model together with the conversation so far and the tools it may use.
#[derive(Debug)]
pub struct Agent<M: Model> {
    model: M,
    config: AgentConfig,
    tools: ToolRegistry,
    /// User, assistant and tool turns. Private and append-only through
    /// [`run`](Self::run), which keeps every assistant turn that asks for
    /// tools followed by its results, a shape providers require. It never
    /// holds the system prompt, which lives in `config` and is put in front of
    /// the history for each request.
    history: Vec<Message>,
}

impl<M: Model> Agent<M> {
    /// Creates an agent with an empty history.
    pub fn new(model: M, config: AgentConfig) -> Self {
        Self {
            model,
            config,
            tools: ToolRegistry::new(),
            history: Vec::new(),
        }
    }

    /// Lets the agent use `tools`, replacing any it had.
    ///
    /// Without tools an agent makes one model call per [`run`](Self::run).
    pub fn with_tools(mut self, tools: ToolRegistry) -> Self {
        self.tools = tools;
        self
    }

    /// The conversation so far, oldest first, without the system prompt.
    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// Adds a user message to the conversation and returns the model's final
    /// reply, which is also added to the history.
    ///
    /// If the model asks for tools, they are run, their results are appended
    /// to the history, and the model is called again, until it answers
    /// without asking for a tool. The returned completion is that last one.
    /// Tool calls from one reply run one after another, in the order the
    /// model gave them.
    ///
    /// # Errors
    ///
    /// Returns [`AgentError::Model`] if a model call fails, and
    /// [`AgentError::MaxIterations`] if the model is still asking for tools
    /// after [`AgentConfig::max_iterations`] calls. Either way the history is
    /// left exactly as it was before the call, so the turn can be retried
    /// without leaving two user messages in a row. Tools already run are not
    /// undone.
    pub async fn run(&mut self, input: impl Into<String>) -> Result<Completion, AgentError> {
        let rollback_length = self.history.len();
        self.history.push(Message::user(input));
        let result = self.run_loop().await;
        if result.is_err() {
            // Also drops tool turns of this run: keeping them would leave an
            // assistant tool-call turn without its results if the loop stopped
            // between the two.
            self.history.truncate(rollback_length);
        }
        result
    }

    async fn run_loop(&mut self) -> Result<Completion, AgentError> {
        for _ in 0..self.config.max_iterations {
            let request = self.build_request();
            let completion = self.model.complete(&request).await?;
            self.history.push(completion.message.clone().into());

            // Stop on the presence of tool calls, not on `finish_reason`:
            // calls are what must be answered, whatever the server reported.
            if completion.message.tool_calls.is_empty() {
                return Ok(completion);
            }
            for call in &completion.message.tool_calls {
                let result = self.tools.execute(call).await;
                self.history.push(result);
            }
        }
        Err(AgentError::MaxIterations(self.config.max_iterations))
    }

    fn build_request(&self) -> CompletionRequest {
        let system = self.config.system_prompt.iter().map(Message::system);
        let messages = system.chain(self.history.iter().cloned()).collect();
        CompletionRequest {
            messages,
            max_tokens: self.config.max_tokens,
            temperature: self.config.temperature,
            top_p: self.config.top_p,
            top_k: self.config.top_k,
            tools: self.tools.definitions(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use super::*;
    use serde::Deserialize;
    use serde_json::{Map, Value, json};

    use crate::model::{
        AssistantMessage, FinishReason, ModelError, ToolArguments, ToolCall, ToolDefinition,
    };
    use crate::tool::{Tool, ToolFuture, parse_arguments};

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
            top_p: Some(0.85),
            top_k: Some(20),
            ..AgentConfig::default()
        };
        let mut agent = Agent::new(&model, config);

        agent.run("x").await.unwrap();

        let requests = model.requests.lock().unwrap();
        assert_eq!(requests[0].max_tokens, Some(64));
        assert_eq!(requests[0].temperature, Some(0.2));
        assert_eq!(requests[0].top_p, Some(0.85));
        assert_eq!(requests[0].top_k, Some(20));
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

    /// Upper-cases its `text` argument.
    struct Shout;

    #[derive(Deserialize)]
    struct ShoutInput {
        text: String,
    }

    impl Tool for Shout {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "shout".to_owned(),
                description: "Upper-cases text".to_owned(),
                parameters: json!({"type": "object"}),
            }
        }

        fn call(&self, arguments: Map<String, Value>) -> ToolFuture<'_> {
            Box::pin(async move {
                let ShoutInput { text } = parse_arguments(arguments)?;
                Ok(text.to_uppercase())
            })
        }
    }

    fn agent_with_shout(model: &ScriptedModel, config: AgentConfig) -> Agent<&ScriptedModel> {
        let mut tools = ToolRegistry::new();
        tools.register(Shout).unwrap();
        Agent::new(model, config).with_tools(tools)
    }

    fn call(id: &str, name: &str, raw_arguments: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments: ToolArguments::parse(raw_arguments),
        }
    }

    fn asking_for(calls: Vec<ToolCall>) -> Completion {
        Completion {
            message: AssistantMessage {
                content: None,
                tool_calls: calls,
            },
            finish_reason: FinishReason::ToolCalls,
            usage: None,
        }
    }

    fn asking_for_shout(id: &str) -> Completion {
        asking_for(vec![call(id, "shout", r#"{"text": "hi"}"#)])
    }

    #[tokio::test]
    async fn runs_the_requested_tool_and_lets_the_model_read_the_result() {
        let model = ScriptedModel::new(vec![Ok(asking_for_shout("call_1")), Ok(completion("HI!"))]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        let reply = agent.run("shout hi").await.unwrap();

        assert_eq!(reply.message.text(), "HI!");
        assert_eq!(
            agent.history(),
            [
                Message::user("shout hi"),
                Message::from(asking_for_shout("call_1").message),
                Message::tool("call_1", "HI"),
                Message::assistant("HI!"),
            ]
        );
        let requests = model.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[1].messages.last(),
            Some(&Message::tool("call_1", "HI"))
        );
    }

    #[tokio::test]
    async fn offers_the_tool_definitions_on_every_model_call() {
        let model =
            ScriptedModel::new(vec![Ok(asking_for_shout("call_1")), Ok(completion("done"))]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        agent.run("go").await.unwrap();

        let requests = model.requests.lock().unwrap();
        for request in requests.iter() {
            assert_eq!(request.tools.len(), 1);
            assert_eq!(request.tools[0].name, "shout");
        }
    }

    #[tokio::test]
    async fn answers_several_calls_of_one_turn_in_order() {
        let calls = vec![
            call("a", "shout", r#"{"text": "one"}"#),
            call("b", "shout", r#"{"text": "two"}"#),
        ];
        let model = ScriptedModel::new(vec![Ok(asking_for(calls)), Ok(completion("ok"))]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        agent.run("go").await.unwrap();

        assert_eq!(agent.history()[2], Message::tool("a", "ONE"));
        assert_eq!(agent.history()[3], Message::tool("b", "TWO"));
    }

    #[tokio::test]
    async fn keeps_looping_while_the_model_keeps_asking_for_tools() {
        let model = ScriptedModel::new(vec![
            Ok(asking_for_shout("1")),
            Ok(asking_for_shout("2")),
            Ok(completion("done")),
        ]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        agent.run("go").await.unwrap();

        assert_eq!(model.requests.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn tells_the_model_when_it_asks_for_an_unknown_tool_and_goes_on() {
        let model = ScriptedModel::new(vec![
            Ok(asking_for(vec![call("1", "teleport", "{}")])),
            Ok(completion("sorry")),
        ]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        let reply = agent.run("go").await.unwrap();

        assert_eq!(reply.message.text(), "sorry");
        assert_eq!(
            agent.history()[2],
            Message::tool(
                "1",
                "error: unknown tool `teleport`; available tools: shout"
            )
        );
    }

    #[tokio::test]
    async fn tells_the_model_when_its_arguments_are_malformed_and_goes_on() {
        let model = ScriptedModel::new(vec![
            Ok(asking_for(vec![call("1", "shout", r#"{"text": "#)])),
            Ok(completion("retrying")),
        ]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());

        agent.run("go").await.unwrap();

        let result = agent.history()[2].content().unwrap();
        assert!(
            result.starts_with("error: invalid arguments for `shout`"),
            "{result}"
        );
    }

    #[tokio::test]
    async fn answers_tool_calls_even_when_no_tools_are_registered() {
        let model = ScriptedModel::new(vec![Ok(asking_for_shout("1")), Ok(completion("ok"))]);
        let mut agent = Agent::new(&model, AgentConfig::default());

        agent.run("go").await.unwrap();

        assert_eq!(
            agent.history()[2],
            Message::tool("1", "error: unknown tool `shout`; available tools: none")
        );
    }

    #[tokio::test]
    async fn stops_after_max_iterations_and_restores_the_history() {
        let model = ScriptedModel::new(vec![
            Ok(asking_for_shout("1")),
            Ok(asking_for_shout("2")),
            Ok(completion("never reached")),
        ]);
        let config = AgentConfig {
            max_iterations: 2,
            ..AgentConfig::default()
        };
        let mut agent = agent_with_shout(&model, config);

        let error = agent.run("go").await.unwrap_err();

        assert!(matches!(error, AgentError::MaxIterations(2)));
        assert_eq!(model.requests.lock().unwrap().len(), 2);
        assert!(agent.history().is_empty());
    }

    #[tokio::test]
    async fn a_model_error_in_the_middle_of_the_loop_restores_the_whole_turn() {
        let model = ScriptedModel::new(vec![
            Ok(completion("earlier")),
            Ok(asking_for_shout("1")),
            Err(ModelError::NoChoices),
        ]);
        let mut agent = agent_with_shout(&model, AgentConfig::default());
        agent.run("first").await.unwrap();
        let before = agent.history().to_vec();

        let error = agent.run("second").await.unwrap_err();

        assert!(matches!(error, AgentError::Model(ModelError::NoChoices)));
        assert_eq!(agent.history(), before);
    }

    #[tokio::test]
    async fn zero_max_iterations_fails_without_calling_the_model() {
        let model = ScriptedModel::saying(&[]);
        let config = AgentConfig {
            max_iterations: 0,
            ..AgentConfig::default()
        };
        let mut agent = Agent::new(&model, config);

        let error = agent.run("go").await.unwrap_err();

        assert!(matches!(error, AgentError::MaxIterations(0)));
        assert!(model.requests.lock().unwrap().is_empty());
    }
}
