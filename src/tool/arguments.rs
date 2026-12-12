//! Turning the arguments a model wrote into a typed value.

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::ToolError;

/// Deserializes a tool's arguments into the type that describes them.
///
/// This is how a tool checks its input: instead of validating against the JSON
/// Schema (which would need a validator), the tool declares a `struct` with the
/// fields it needs and lets `serde` reject anything else. The `serde` message
/// names the missing field or the wrong type, which is usually enough for the
/// model to fix its next call.
///
/// # Errors
///
/// Returns a [`ToolError`] if the arguments do not match `T`.
pub fn parse_arguments<T: DeserializeOwned>(arguments: Map<String, Value>) -> Result<T, ToolError> {
    serde_json::from_value(Value::Object(arguments))
        .map_err(|error| ToolError::new(format!("invalid arguments: {error}")))
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    #[derive(Debug, Deserialize, PartialEq)]
    struct Point {
        x: i64,
        y: i64,
    }

    fn object(value: Value) -> Map<String, Value> {
        let Value::Object(map) = value else {
            panic!("test input must be an object");
        };
        map
    }

    #[test]
    fn parses_arguments_that_match_the_type() {
        let point: Point = parse_arguments(object(json!({"x": 1, "y": 2}))).unwrap();
        assert_eq!(point, Point { x: 1, y: 2 });
    }

    #[test]
    fn names_the_missing_field_in_the_error() {
        let error = parse_arguments::<Point>(object(json!({"x": 1}))).unwrap_err();
        assert!(error.to_string().contains("missing field `y`"), "{error}");
    }

    #[test]
    fn rejects_a_value_of_the_wrong_type() {
        let error = parse_arguments::<Point>(object(json!({"x": "one", "y": 2}))).unwrap_err();
        assert!(
            error.to_string().starts_with("invalid arguments: "),
            "{error}"
        );
    }
}
