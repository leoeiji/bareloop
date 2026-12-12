//! Adapter for any server that speaks the [OpenAI Chat Completions] wire
//! format: OpenAI itself, Ollama, vLLM, llama.cpp, LM Studio, OpenRouter, ...
//!
//! The adapter is deliberately not tied to one vendor: the caller always
//! supplies the base URL, and the API key is optional because local servers
//! usually do not need one. Provider-specific extras are out of scope here;
//! they belong in their own adapter.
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
//!     CompletionRequest, Message, Model, openai_compatible::OpenAiCompatibleModel,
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
//! println!("{}", completion.message.content);
//! # Ok(())
//! # }
//! ```
//!
//! [OpenAI Chat Completions]: https://platform.openai.com/docs/api-reference/chat

use serde::{Deserialize, Serialize};

use super::{Completion, CompletionRequest, FinishReason, Message, Model, ModelError, Role, Usage};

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
    // Newer models reject the older `max_tokens` name.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Debug, Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: &'a str,
}

impl<'a> WireRequest<'a> {
    fn new(model: &'a str, request: &'a CompletionRequest) -> Self {
        Self {
            model,
            messages: request
                .messages
                .iter()
                .map(|message| WireMessage {
                    role: role_name(message.role),
                    content: &message.content,
                })
                .collect(),
            max_completion_tokens: request.max_tokens,
            temperature: request.temperature,
        }
    }
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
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
    // `content` is null when the model refuses, in which case `refusal` is set.
    content: Option<String>,
    refusal: Option<String>,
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

    let content = match (choice.message.content, choice.message.refusal) {
        (Some(content), _) => content,
        (None, Some(refusal)) => return Err(ModelError::Refused(refusal)),
        // An empty reply with no refusal is legal (e.g. cut off immediately by
        // the token limit); the finish reason tells the caller why.
        (None, None) => String::new(),
    };

    Ok(Completion {
        message: Message::assistant(content),
        finish_reason: parse_finish_reason(choice.finish_reason),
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
        };
        let body = serde_json::to_value(WireRequest::new("gpt-test", &request)).unwrap();
        assert_eq!(body["max_completion_tokens"], 16);
        assert_eq!(body["temperature"], 0.5);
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
        assert_eq!(completion.message, Message::assistant("hello"));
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
            parse_finish_reason(Some("tool_calls".to_owned())),
            FinishReason::Other("tool_calls".to_owned())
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
        assert_eq!(completion.message.content, "ok");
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
        ] {
            assert_eq!(parse_finish_reason(Some(wire.to_owned())), expected);
        }
    }

    #[test]
    fn maps_roles_to_wire_names() {
        assert_eq!(role_name(Role::System), "system");
        assert_eq!(role_name(Role::User), "user");
        assert_eq!(role_name(Role::Assistant), "assistant");
    }

    #[test]
    fn returns_empty_reply_when_content_and_refusal_are_both_null() {
        let body = r#"{"choices": [{"message": {"content": null}, "finish_reason": "length"}]}"#;
        let completion = parse_completion(body).unwrap();
        assert_eq!(completion.message.content, "");
        assert_eq!(completion.finish_reason, FinishReason::Length);
    }

    fn sample_request() -> CompletionRequest {
        CompletionRequest::new(vec![Message::user("hi")])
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
