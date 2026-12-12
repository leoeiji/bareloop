//! The arguments of a tool call, parsed at the boundary.
//!
//! # The concept
//!
//! When a model calls a tool, it writes the arguments as *text* that is
//! supposed to be a JSON object matching the tool's schema. Nothing enforces
//! that: small or local models regularly emit truncated or malformed JSON.
//!
//! Failing the whole request on bad arguments would kill an agent over a
//! mistake the model could fix itself, if it were told. So parsing never
//! fails; it produces a [`ToolArguments`] that says which case we are in, and
//! the invalid case keeps the original text and the reason. Whoever executes
//! the tool can report that reason back to the model as the tool's result.
//!
//! This module is pure (no I/O, no provider knowledge) so the parsing rules
//! are tested in isolation from any adapter.

use serde_json::{Map, Value};

/// The arguments of a [`ToolCall`](super::ToolCall).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolArguments {
    /// The text was a well-formed JSON object.
    Valid(Map<String, Value>),
    /// The text could not be used as arguments.
    Invalid {
        /// The text exactly as the model wrote it, so it can be echoed back
        /// to the provider unchanged.
        raw: String,
        /// Why the text was rejected, phrased so it can be shown to the model.
        error: String,
    },
}

impl ToolArguments {
    /// Parses the arguments text produced by a model.
    ///
    /// Never fails: malformed input becomes [`ToolArguments::Invalid`].
    ///
    /// Two rules are worth knowing:
    /// - Arguments must be a JSON *object*. A bare string or number is valid
    ///   JSON but cannot be matched to named parameters.
    /// - Empty text counts as an empty object. Some servers send `""` instead
    ///   of `"{}"` for tools that take no parameters.
    pub fn parse(raw: &str) -> Self {
        if raw.trim().is_empty() {
            return Self::Valid(Map::new());
        }
        match serde_json::from_str::<Value>(raw) {
            Ok(Value::Object(map)) => Self::Valid(map),
            Ok(other) => Self::invalid(
                raw,
                format!(
                    "arguments must be a JSON object, got {}",
                    json_type_name(&other)
                ),
            ),
            Err(error) => Self::invalid(raw, format!("arguments are not valid JSON: {error}")),
        }
    }

    /// Renders the arguments as the JSON text providers expect on the wire.
    ///
    /// Invalid arguments are returned verbatim, so a conversation can be sent
    /// back to the provider exactly as the model wrote it.
    pub fn to_json_string(&self) -> String {
        match self {
            Self::Valid(map) => {
                serde_json::to_string(map).expect("a map with string keys always serializes")
            }
            Self::Invalid { raw, .. } => raw.clone(),
        }
    }

    fn invalid(raw: &str, error: String) -> Self {
        Self::Invalid {
            raw: raw.to_owned(),
            error,
        }
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn object(value: Value) -> Map<String, Value> {
        let Value::Object(map) = value else {
            panic!("test fixture must be a JSON object");
        };
        map
    }

    #[test]
    fn parses_a_json_object() {
        assert_eq!(
            ToolArguments::parse(r#"{"city": "Paris", "days": 3}"#),
            ToolArguments::Valid(object(json!({"city": "Paris", "days": 3})))
        );
    }

    #[test]
    fn treats_empty_text_as_an_empty_object() {
        assert_eq!(ToolArguments::parse(""), ToolArguments::Valid(Map::new()));
        assert_eq!(
            ToolArguments::parse("  \n"),
            ToolArguments::Valid(Map::new())
        );
    }

    #[test]
    fn keeps_raw_text_and_reason_when_json_is_malformed() {
        let arguments = ToolArguments::parse(r#"{"city": "Par"#);
        let ToolArguments::Invalid { raw, error } = arguments else {
            panic!("truncated JSON must be invalid");
        };
        assert_eq!(raw, r#"{"city": "Par"#);
        assert!(error.starts_with("arguments are not valid JSON"));
    }

    #[test]
    fn rejects_valid_json_that_is_not_an_object() {
        for (raw, kind) in [
            ("[1, 2]", "an array"),
            ("\"Paris\"", "a string"),
            ("42", "a number"),
            ("true", "a boolean"),
            ("null", "null"),
        ] {
            assert_eq!(
                ToolArguments::parse(raw),
                ToolArguments::Invalid {
                    raw: raw.to_owned(),
                    error: format!("arguments must be a JSON object, got {kind}"),
                }
            );
        }
    }

    #[test]
    fn renders_valid_arguments_as_compact_json() {
        let arguments = ToolArguments::parse(r#"{ "a" : 1 }"#);
        assert_eq!(arguments.to_json_string(), r#"{"a":1}"#);
    }

    #[test]
    fn renders_invalid_arguments_exactly_as_received() {
        let arguments = ToolArguments::parse("{oops");
        assert_eq!(arguments.to_json_string(), "{oops");
    }
}
