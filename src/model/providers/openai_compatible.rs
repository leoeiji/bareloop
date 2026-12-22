//! Adapter for any server that speaks the [OpenAI Chat Completions] wire
//! format: OpenAI itself, Ollama, vLLM, llama.cpp, LM Studio, OpenRouter, ...
//!
//! The adapter is deliberately not tied to one vendor: the caller always
//! supplies the base URL, and the API key is optional because local servers
//! usually do not need one. Provider-specific extras are out of scope here;
//! they belong in their own adapter.
//!
//! Text and tool calling are supported; streaming is not.
//!
//! # How a request travels
//!
//! 1. `WireRequest` turns our neutral [`CompletionRequest`] into the JSON
//!    body OpenAI expects.
//! 2. The body is POSTed to `{base_url}/chat/completions`, with the API key (if
//!    any) as a bearer token.
//! 3. `interpret_response` turns the status and body back into a neutral
//!    [`Completion`] or a typed [`ModelError`].
//!
//! Steps 1 and 3 are pure, which is why they carry the unit tests.
//!
//! # Example
//!
//! ```no_run
//! use bareloop::model::{
//!     CompletionRequest, Message, Model, providers::OpenAiCompatibleModel,
//! };
//!
//! # async fn run() -> Result<(), bareloop::model::ModelError> {
//! // A local Ollama server needs no key; hosted providers do.
//! let local = OpenAiCompatibleModel::new("http://localhost:11434/v1", "llama3.2");
//! let hosted = OpenAiCompatibleModel::new("https://api.openai.com/v1", "gpt-4o-mini")
//!     .with_api_key("sk-...");
//! # let model = local;
//! let request = CompletionRequest::new(vec![Message::user("Say hi")]);
//! let completion = model.complete(&request).await?;
//! println!("{}", completion.message.text());
//! # Ok(())
//! # }
//! ```
//!
//! [OpenAI Chat Completions]: https://platform.openai.com/docs/api-reference/chat

use serde::{Deserialize, Serialize};

use crate::model::{
    AssistantMessage, Completion, CompletionRequest, FinishReason, Message, Model, ModelError,
    ToolArguments, ToolCall, ToolDefinition, Usage,
};

/// A chat model served by an OpenAI-compatible server.
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleModel {
    client: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
}

impl OpenAiCompatibleModel {
    /// Creates an adapter for `model` served at `base_url`.
    ///
    /// `base_url` is the prefix that `/chat/completions` is appended to, such
    /// as `https://api.openai.com/v1` or `http://localhost:11434/v1`. A
    /// trailing slash is dropped so the path joins unambiguously.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key: None,
            model: model.into(),
        }
    }

    /// Sends `api_key` as a bearer token on every request.
    #[must_use]
    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Builds the HTTP request without sending it, so tests can inspect it.
    fn build_request(&self, request: &CompletionRequest) -> reqwest::Result<reqwest::Request> {
        let body = WireRequest::new(&self.model, request);
        let mut builder = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(&body);
        if let Some(api_key) = &self.api_key {
            builder = builder.bearer_auth(api_key);
        }
        builder.build()
    }
}

impl Model for OpenAiCompatibleModel {
    async fn complete(&self, request: &CompletionRequest) -> Result<Completion, ModelError> {
        let http_request = self.build_request(request).map_err(ModelError::Transport)?;
        let response = self
            .client
            .execute(http_request)
            .await
            .map_err(ModelError::Transport)?;

        // Read the body as text first: on failure we want the raw body for the
        // error message, and on success a parse error should not lose it.
        let status = response.status().as_u16();
        let text = response.text().await.map_err(ModelError::Transport)?;
        interpret_response(status, &text)
    }
}

/// Maps an HTTP status and body to a [`Completion`] or a [`ModelError`].
fn interpret_response(status: u16, body: &str) -> Result<Completion, ModelError> {
    if (200..300).contains(&status) {
        parse_completion(body)
    } else {
        Err(ModelError::Api {
            status,
            message: error_message(body),
        })
    }
}

// The `Wire*` types mirror the provider's JSON and nothing else. They stay
// private so provider quirks never leak into the neutral types.

/// Body of `POST /chat/completions`.
#[derive(Debug, Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    // Servers reject an empty `tools` array, so it is omitted when unused.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    // Newer models reject the older `max_tokens` name.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    // Not in the official OpenAI spec; supported by compatible servers such as
    // vLLM, llama.cpp, Ollama and OpenRouter. Omitted when `None` so strict
    // servers never see it.
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
}

/// One message, tagged by its `role` the way the provider expects.
#[derive(Debug, Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum WireMessage<'a> {
    System {
        content: &'a str,
    },
    User {
        content: &'a str,
    },
    Assistant {
        // Serialized as `null` (not omitted) when the turn is only tool calls.
        content: Option<&'a str>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<WireToolCallOut<'a>>,
    },
    Tool {
        tool_call_id: &'a str,
        content: &'a str,
    },
}

#[derive(Debug, Serialize)]
struct WireToolCallOut<'a> {
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunctionCallOut<'a>,
}

#[derive(Debug, Serialize)]
struct WireFunctionCallOut<'a> {
    name: &'a str,
    // The provider wants the arguments as a JSON *string*, not an object.
    arguments: String,
}

#[derive(Debug, Serialize)]
struct WireTool<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    function: WireFunctionDefinition<'a>,
}

#[derive(Debug, Serialize)]
struct WireFunctionDefinition<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a serde_json::Value,
}

impl<'a> WireRequest<'a> {
    fn new(model: &'a str, request: &'a CompletionRequest) -> Self {
        Self {
            model,
            messages: request.messages.iter().map(WireMessage::from).collect(),
            tools: request.tools.iter().map(WireTool::from).collect(),
            max_completion_tokens: request.max_tokens,
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
        }
    }
}

impl<'a> From<&'a Message> for WireMessage<'a> {
    fn from(message: &'a Message) -> Self {
        match message {
            Message::System { content } => Self::System { content },
            Message::User { content } => Self::User { content },
            Message::Assistant(message) => Self::Assistant {
                content: message.content.as_deref(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(WireToolCallOut::from)
                    .collect(),
            },
            Message::Tool {
                tool_call_id,
                content,
            } => Self::Tool {
                tool_call_id,
                content,
            },
        }
    }
}

impl<'a> From<&'a ToolCall> for WireToolCallOut<'a> {
    fn from(call: &'a ToolCall) -> Self {
        Self {
            id: &call.id,
            kind: "function",
            function: WireFunctionCallOut {
                name: &call.name,
                arguments: call.arguments.to_json_string(),
            },
        }
    }
}

impl<'a> From<&'a ToolDefinition> for WireTool<'a> {
    fn from(tool: &'a ToolDefinition) -> Self {
        Self {
            kind: "function",
            function: WireFunctionDefinition {
                name: &tool.name,
                description: &tool.description,
                parameters: &tool.parameters,
            },
        }
    }
}

/// The parts of the response body we read; unknown fields are ignored.
#[derive(Debug, Deserialize)]
struct WireResponse {
    choices: Vec<WireChoice>,
    usage: Option<WireUsage>,
}

#[derive(Debug, Deserialize)]
struct WireChoice {
    message: WireReply,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WireReply {
    // `content` is null when the model refuses (then `refusal` is set) or when
    // it only asks for tool calls.
    content: Option<String>,
    refusal: Option<String>,
    // Some servers send `null` instead of omitting the field.
    tool_calls: Option<Vec<WireToolCallIn>>,
}

#[derive(Debug, Deserialize)]
struct WireToolCallIn {
    id: String,
    function: WireFunctionCallIn,
}

#[derive(Debug, Deserialize)]
struct WireFunctionCallIn {
    name: String,
    // A JSON-encoded string, which the model may have gotten wrong.
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct WireUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

#[derive(Debug, Deserialize)]
struct WireErrorBody {
    error: WireError,
}

#[derive(Debug, Deserialize)]
struct WireError {
    message: String,
}

/// Parses a successful response body, taking the first choice as the reply.
///
/// We never request more than one choice, so the first is the only one.
fn parse_completion(body: &str) -> Result<Completion, ModelError> {
    let response: WireResponse = serde_json::from_str(body).map_err(ModelError::InvalidResponse)?;
    let choice = response
        .choices
        .into_iter()
        .next()
        .ok_or(ModelError::NoChoices)?;

    let tool_calls: Vec<ToolCall> = choice
        .message
        .tool_calls
        .unwrap_or_default()
        .into_iter()
        .map(|call| ToolCall {
            id: call.id,
            name: call.function.name,
            arguments: ToolArguments::parse(&call.function.arguments),
        })
        .collect();

    let content = match (choice.message.content, choice.message.refusal) {
        (Some(content), _) => Some(content),
        // A reply made only of tool calls has no text; that is not a refusal.
        (None, _) if !tool_calls.is_empty() => None,
        (None, Some(refusal)) => return Err(ModelError::Refused(refusal)),
        // An empty reply with no refusal is legal (e.g. cut off immediately by
        // the token limit); the finish reason tells the caller why.
        (None, None) => None,
    };

    let mut finish_reason = parse_finish_reason(choice.finish_reason);
    // Quirk: several OpenAI-compatible servers (Ollama, vLLM, ...) report
    // "stop" even when the model asked for tools. The presence of tool calls is
    // the reliable signal, so normalize it. A `length` cutoff is kept as is,
    // because the arguments may then be truncated.
    if !tool_calls.is_empty() && finish_reason == FinishReason::Stop {
        finish_reason = FinishReason::ToolCalls;
    }

    Ok(Completion {
        message: AssistantMessage {
            content,
            tool_calls,
        },
        finish_reason,
        usage: response.usage.map(|usage| Usage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
        }),
    })
}

/// Maps the provider's finish reason string, preserving ones we do not model.
fn parse_finish_reason(reason: Option<String>) -> FinishReason {
    match reason.as_deref() {
        Some("stop") => FinishReason::Stop,
        Some("length") => FinishReason::Length,
        Some("content_filter") => FinishReason::ContentFilter,
        Some("tool_calls") => FinishReason::ToolCalls,
        Some(other) => FinishReason::Other(other.to_owned()),
        None => FinishReason::Other("unknown".to_owned()),
    }
}

/// Extracts the provider's message from an error body, falling back to the raw
/// body (proxies and gateways often answer with HTML or plain text).
fn error_message(body: &str) -> String {
    serde_json::from_str::<WireErrorBody>(body)
        .map(|parsed| parsed.error.message)
        .unwrap_or_else(|_| body.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serializes_messages_and_omits_unset_options() {
        let request =
            CompletionRequest::new(vec![Message::system("be brief"), Message::user("hi")]);
        let body = serde_json::to_value(WireRequest::new("gpt-test", &request)).unwrap();
        assert_eq!(
            body,
            json!({
                "model": "gpt-test",
                "messages": [
                    {"role": "system", "content": "be brief"},
                    {"role": "user", "content": "hi"},
                ],
            })
        );
    }

    #[test]
    fn serializes_sampling_options_when_set() {
        let request = CompletionRequest {
            messages: vec![Message::user("hi")],
            max_tokens: Some(16),
            temperature: Some(0.5),
            top_p: Some(0.9),
            top_k: Some(40),
            tools: Vec::new(),
        };
        let body = serde_json::to_value(WireRequest::new("gpt-test", &request)).unwrap();
        assert_eq!(body["max_completion_tokens"], 16);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["top_k"], 40);
    }

    #[test]
    fn parses_reply_finish_reason_and_usage() {
        let body = json!({
            "choices": [{
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "length",
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        })
        .to_string();

        let completion = parse_completion(&body).unwrap();
        assert_eq!(completion.message, AssistantMessage::from_text("hello"));
        assert_eq!(completion.finish_reason, FinishReason::Length);
        assert_eq!(
            completion.usage,
            Some(Usage {
                prompt_tokens: 3,
                completion_tokens: 1
            })
        );
    }

    #[test]
    fn keeps_unknown_finish_reasons_verbatim() {
        assert_eq!(
            parse_finish_reason(Some("brand_new".to_owned())),
            FinishReason::Other("brand_new".to_owned())
        );
    }

    #[test]
    fn returns_error_when_response_has_no_choices() {
        let result = parse_completion(r#"{"choices": []}"#);
        assert!(matches!(result, Err(ModelError::NoChoices)));
    }

    #[test]
    fn returns_error_when_model_refuses() {
        let body = json!({
            "choices": [{
                "message": {"content": null, "refusal": "cannot help"},
                "finish_reason": "stop",
            }],
        })
        .to_string();
        assert!(matches!(
            parse_completion(&body),
            Err(ModelError::Refused(reason)) if reason == "cannot help"
        ));
    }

    #[test]
    fn returns_error_when_body_is_not_json() {
        assert!(matches!(
            parse_completion("<html>"),
            Err(ModelError::InvalidResponse(_))
        ));
    }

    #[test]
    fn interprets_success_status_as_a_completion() {
        let body = r#"{"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}"#;
        let completion = interpret_response(200, body).unwrap();
        assert_eq!(completion.message.text(), "ok");
        assert_eq!(completion.usage, None);
    }

    #[test]
    fn returns_api_error_with_provider_message_for_failure_status() {
        let body = r#"{"error": {"message": "rate limited"}}"#;
        assert!(matches!(
            interpret_response(429, body),
            Err(ModelError::Api { status: 429, message }) if message == "rate limited"
        ));
    }

    #[test]
    fn returns_api_error_even_if_failure_body_looks_like_a_completion() {
        let body = r#"{"choices": [{"message": {"content": "ok"}}]}"#;
        assert!(matches!(
            interpret_response(500, body),
            Err(ModelError::Api { status: 500, .. })
        ));
    }

    #[test]
    fn extracts_provider_error_message() {
        let body = r#"{"error": {"message": "bad key", "type": "auth"}}"#;
        assert_eq!(error_message(body), "bad key");
    }

    #[test]
    fn falls_back_to_raw_body_for_unstructured_errors() {
        assert_eq!(error_message("bad gateway"), "bad gateway");
    }

    #[test]
    fn reports_unknown_finish_reason_when_provider_sends_none() {
        assert_eq!(
            parse_finish_reason(None),
            FinishReason::Other("unknown".to_owned())
        );
    }

    #[test]
    fn maps_known_finish_reasons() {
        for (wire, expected) in [
            ("stop", FinishReason::Stop),
            ("length", FinishReason::Length),
            ("content_filter", FinishReason::ContentFilter),
            ("tool_calls", FinishReason::ToolCalls),
        ] {
            assert_eq!(parse_finish_reason(Some(wire.to_owned())), expected);
        }
    }

    #[test]
    fn returns_reply_without_text_when_content_and_refusal_are_both_null() {
        let body = r#"{"choices": [{"message": {"content": null}, "finish_reason": "length"}]}"#;
        let completion = parse_completion(body).unwrap();
        assert_eq!(completion.message.content, None);
        assert_eq!(completion.finish_reason, FinishReason::Length);
    }

    fn sample_request() -> CompletionRequest {
        CompletionRequest::new(vec![Message::user("hi")])
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".to_owned(),
            description: "Current weather for a city".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }),
        }
    }

    fn tool_call_body(finish_reason: &str) -> String {
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
                        {"id": "call_2", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}},
                    ],
                },
                "finish_reason": finish_reason,
            }],
        })
        .to_string()
    }

    #[test]
    fn serializes_offered_tools_as_functions() {
        let request = CompletionRequest {
            tools: vec![weather_tool()],
            ..sample_request()
        };
        let body = serde_json::to_value(WireRequest::new("m", &request)).unwrap();
        assert_eq!(
            body["tools"],
            json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }])
        );
    }

    #[test]
    fn omits_tools_when_none_are_offered() {
        let body = serde_json::to_value(WireRequest::new("m", &sample_request())).unwrap();
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn serializes_a_tool_call_turn_and_its_result() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "get_weather".to_owned(),
            arguments: ToolArguments::parse(r#"{"city": "Paris"}"#),
        };
        let request = CompletionRequest::new(vec![
            Message::user("weather in Paris?"),
            AssistantMessage {
                content: None,
                tool_calls: vec![call],
            }
            .into(),
            Message::tool("call_1", "sunny"),
        ]);
        let body = serde_json::to_value(WireRequest::new("m", &request)).unwrap();
        assert_eq!(
            body["messages"],
            json!([
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            ])
        );
    }

    #[test]
    fn echoes_malformed_arguments_back_exactly_as_the_model_wrote_them() {
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "get_weather".to_owned(),
            arguments: ToolArguments::parse(r#"{"city": "Par"#),
        };
        let request = CompletionRequest::new(vec![
            AssistantMessage {
                content: None,
                tool_calls: vec![call],
            }
            .into(),
        ]);
        let body = serde_json::to_value(WireRequest::new("m", &request)).unwrap();
        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["arguments"],
            r#"{"city": "Par"#
        );
    }

    #[test]
    fn parses_tool_calls_in_order_with_parsed_arguments() {
        let completion = parse_completion(&tool_call_body("tool_calls")).unwrap();
        assert_eq!(completion.message.content, None);
        assert_eq!(completion.finish_reason, FinishReason::ToolCalls);

        let calls = &completion.message.tool_calls;
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            calls[0].arguments,
            ToolArguments::parse(r#"{"city": "Paris"}"#)
        );
        assert_eq!(calls[1].id, "call_2");
    }

    #[test]
    fn reports_tool_calls_even_when_the_server_says_stop() {
        let completion = parse_completion(&tool_call_body("stop")).unwrap();
        assert_eq!(completion.finish_reason, FinishReason::ToolCalls);
    }

    #[test]
    fn keeps_length_finish_reason_when_tool_calls_may_be_truncated() {
        let completion = parse_completion(&tool_call_body("length")).unwrap();
        assert_eq!(completion.finish_reason, FinishReason::Length);
    }

    #[test]
    fn keeps_text_that_comes_with_tool_calls() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": "let me check",
                    "tool_calls": [{"id": "c", "type": "function",
                        "function": {"name": "t", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
        })
        .to_string();
        let completion = parse_completion(&body).unwrap();
        assert_eq!(completion.message.text(), "let me check");
        assert_eq!(completion.message.tool_calls.len(), 1);
    }

    #[test]
    fn surfaces_malformed_tool_arguments_instead_of_failing() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{"id": "c", "type": "function",
                        "function": {"name": "t", "arguments": "{\"city\": "}}],
                },
                "finish_reason": "tool_calls",
            }],
        })
        .to_string();
        let completion = parse_completion(&body).unwrap();
        assert!(matches!(
            completion.message.tool_calls[0].arguments,
            ToolArguments::Invalid { .. }
        ));
    }

    #[test]
    fn accepts_null_tool_calls_as_no_tool_calls() {
        let body = r#"{"choices": [{"message": {"content": "hi", "tool_calls": null}, "finish_reason": "stop"}]}"#;
        let completion = parse_completion(body).unwrap();
        assert!(completion.message.tool_calls.is_empty());
        assert_eq!(completion.finish_reason, FinishReason::Stop);
    }

    #[test]
    fn prefers_tool_calls_over_refusal_when_both_are_present() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": null,
                    "refusal": "no",
                    "tool_calls": [{"id": "c", "type": "function",
                        "function": {"name": "t", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
        })
        .to_string();
        assert!(parse_completion(&body).is_ok());
    }

    #[test]
    fn returns_error_when_a_tool_call_has_no_id() {
        let body = r#"{"choices": [{"message": {"content": null, "tool_calls": [
            {"function": {"name": "t", "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}"#;
        assert!(matches!(
            parse_completion(body),
            Err(ModelError::InvalidResponse(_))
        ));
    }

    #[test]
    fn posts_to_chat_completions_under_the_given_base_url() {
        let model = OpenAiCompatibleModel::new("http://localhost:11434/v1", "llama");
        let http_request = model.build_request(&sample_request()).unwrap();
        assert_eq!(http_request.method(), reqwest::Method::POST);
        assert_eq!(
            http_request.url().as_str(),
            "http://localhost:11434/v1/chat/completions"
        );
    }

    #[test]
    fn trims_trailing_slash_from_base_url() {
        let model = OpenAiCompatibleModel::new("http://localhost:11434/v1/", "llama");
        let http_request = model.build_request(&sample_request()).unwrap();
        assert_eq!(http_request.url().path(), "/v1/chat/completions");
    }

    #[test]
    fn sends_no_authorization_header_without_an_api_key() {
        let model = OpenAiCompatibleModel::new("http://localhost:11434/v1", "llama");
        let http_request = model.build_request(&sample_request()).unwrap();
        assert!(http_request.headers().get("authorization").is_none());
    }

    #[test]
    fn sends_api_key_as_bearer_token() {
        let model =
            OpenAiCompatibleModel::new("https://example.test/v1", "m").with_api_key("secret");
        let http_request = model.build_request(&sample_request()).unwrap();
        assert_eq!(http_request.headers()["authorization"], "Bearer secret");
    }

    #[test]
    fn sends_the_configured_model_name_in_the_body() {
        let model = OpenAiCompatibleModel::new("https://example.test/v1", "my-model");
        let http_request = model.build_request(&sample_request()).unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(http_request.body().unwrap().as_bytes().unwrap()).unwrap();
        assert_eq!(body["model"], "my-model");
    }
}
