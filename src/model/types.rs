//! Provider-neutral types describing a conversation with a model.
//!
//! These types model *what a conversation is*, not how any one provider
//! encodes it. Adapters convert to and from provider JSON at the boundary.

use super::{ToolCall, ToolDefinition};

/// One turn of a conversation.
///
/// An enum rather than a `role` plus a `content` string: each kind of turn
/// carries exactly the data it can have. Only an assistant turn can contain
/// tool calls, and only a tool turn points back at the call it answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// Instructions that frame the whole conversation.
    System {
        /// The instructions.
        content: String,
    },
    /// The human (or program) talking to the model.
    User {
        /// The text of the message.
        content: String,
    },
    /// The model itself.
    Assistant(AssistantMessage),
    /// The result of running a tool the assistant asked for.
    Tool {
        /// The [`ToolCall::id`] this message answers.
        tool_call_id: String,
        /// What the tool returned, or why it failed, as text for the model.
        content: String,
    },
}

impl Message {
    /// Creates a system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::System {
            content: content.into(),
        }
    }

    /// Creates a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::User {
            content: content.into(),
        }
    }

    /// Creates a plain-text assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::Assistant(AssistantMessage::from_text(content))
    }

    /// Creates the result of a tool call.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::Tool {
            tool_call_id: tool_call_id.into(),
            content: content.into(),
        }
    }

    /// The text of the message, if it has any.
    ///
    /// Only an assistant message can lack text (when it consists of tool calls
    /// alone).
    pub fn content(&self) -> Option<&str> {
        match self {
            Self::System { content } | Self::User { content } | Self::Tool { content, .. } => {
                Some(content)
            }
            Self::Assistant(message) => message.content.as_deref(),
        }
    }
}

impl From<AssistantMessage> for Message {
    fn from(message: AssistantMessage) -> Self {
        Self::Assistant(message)
    }
}

/// What the model said in one turn: text, tool calls, or both.
///
/// It is a type of its own (and not just `Message::Assistant { .. }`) so that
/// a [`Completion`] can only ever hold an assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AssistantMessage {
    /// The generated text; `None` when the model only asked for tool calls.
    pub content: Option<String>,
    /// Tools the model wants run, in the order it asked for them.
    pub tool_calls: Vec<ToolCall>,
}

impl AssistantMessage {
    /// Creates a message with text and no tool calls.
    pub fn from_text(content: impl Into<String>) -> Self {
        Self {
            content: Some(content.into()),
            tool_calls: Vec::new(),
        }
    }

    /// The generated text, or `""` if there is none.
    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or_default()
    }
}

/// A provider-neutral request for the next assistant message.
///
/// The model name is not part of the request: it belongs to the adapter, so
/// the same request can be sent to different models.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompletionRequest {
    /// The conversation so far, oldest first.
    pub messages: Vec<Message>,
    /// Upper bound on generated tokens; the provider default applies if `None`.
    pub max_tokens: Option<u32>,
    /// Sampling temperature; the provider default applies if `None`.
    ///
    /// Lower values make output more deterministic. Some models only accept
    /// their default and will reject an explicit value.
    pub temperature: Option<f64>,
    /// Nucleus sampling cutoff in `(0.0, 1.0]`; the provider default applies
    /// if `None`.
    ///
    /// Keeps only the smallest set of tokens whose probabilities sum to at
    /// least `top_p`. Usually tuned instead of `temperature`, not alongside
    /// it.
    pub top_p: Option<f64>,
    /// Restricts sampling to the `k` most likely next tokens; the provider
    /// default applies if `None`.
    ///
    /// Not part of the official OpenAI Chat Completions API: servers that
    /// reject unknown fields will return an error if this is set.
    pub top_k: Option<u32>,
    /// Tools the model may call; none are offered if empty.
    pub tools: Vec<ToolDefinition>,
}

impl CompletionRequest {
    /// Creates a request with the given conversation and provider defaults.
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}

/// Why the model stopped generating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model reached a natural end or a stop sequence.
    Stop,
    /// Generation was cut off by the token limit.
    Length,
    /// The provider's content filter interrupted the reply.
    ContentFilter,
    /// The model stopped to ask for tool calls.
    ToolCalls,
    /// A reason this crate does not model yet, kept verbatim.
    Other(String),
}

/// Token accounting for one completion.
///
/// Tokens are what providers bill and limit by, so tracking them is the first
/// step towards managing cost and context size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// Tokens in the prompt.
    pub prompt_tokens: u32,
    /// Tokens generated by the model.
    pub completion_tokens: u32,
}

/// The model's reply to a [`CompletionRequest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The generated assistant message.
    pub message: AssistantMessage,
    /// Why generation ended.
    pub finish_reason: FinishReason,
    /// Token usage, if the provider reported it.
    pub usage: Option<Usage>,
}

/// An incremental update produced while a model is generating a reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// A new piece of generated text, appended to what came before.
    TextDelta(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn message_constructors_build_the_matching_variant() {
        assert!(matches!(Message::system("a"), Message::System { .. }));
        assert!(matches!(Message::user("a"), Message::User { .. }));
        assert!(matches!(Message::assistant("a"), Message::Assistant(_)));
        assert!(matches!(Message::tool("id", "a"), Message::Tool { .. }));
    }

    #[test]
    fn content_returns_the_text_of_every_kind_of_message() {
        assert_eq!(Message::system("s").content(), Some("s"));
        assert_eq!(Message::user("u").content(), Some("u"));
        assert_eq!(Message::assistant("a").content(), Some("a"));
        assert_eq!(Message::tool("id", "t").content(), Some("t"));
    }

    #[test]
    fn content_is_none_for_an_assistant_message_with_only_tool_calls() {
        let message = Message::from(AssistantMessage::default());
        assert_eq!(message.content(), None);
    }

    #[test]
    fn tool_message_keeps_the_id_of_the_call_it_answers() {
        assert!(matches!(
            Message::tool("call_1", "ok"),
            Message::Tool { tool_call_id, .. } if tool_call_id == "call_1"
        ));
    }

    #[test]
    fn assistant_text_is_empty_when_there_is_no_content() {
        assert_eq!(AssistantMessage::default().text(), "");
        assert_eq!(AssistantMessage::from_text("hi").text(), "hi");
    }

    #[test]
    fn new_request_leaves_sampling_options_to_the_provider() {
        let request = CompletionRequest::new(vec![Message::user("hi")]);
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.max_tokens, None);
        assert_eq!(request.temperature, None);
        assert_eq!(request.top_p, None);
        assert_eq!(request.top_k, None);
        assert!(request.tools.is_empty());
    }
}
