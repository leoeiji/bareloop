//! Shared helpers for live integration tests.

use std::collections::HashMap;

use bareloop::model::{ToolDefinition, providers::OpenAiCompatibleModel};
use serde_json::json;

pub fn parse_dotenv(contents: &str) -> HashMap<String, String> {
    let mut vars = HashMap::new();
    for line in contents.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .or_else(|| value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
            .unwrap_or(value);
        vars.insert(key.to_owned(), value.to_owned());
    }
    vars
}

fn load_env() -> HashMap<String, String> {
    std::fs::read_to_string(".env")
        .map(|contents| parse_dotenv(&contents))
        .unwrap_or_default()
}

fn env_var(dotenv: &HashMap<String, String>, key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .or_else(|| dotenv.get(key).cloned())
        .filter(|value| !value.is_empty())
}

pub fn model_from_env() -> OpenAiCompatibleModel {
    let dotenv = load_env();
    let base_url = env_var(&dotenv, "BARELOOP_BASE_URL")
        .expect("BARELOOP_BASE_URL must be set in the environment or .env");
    let model_name = env_var(&dotenv, "BARELOOP_MODEL")
        .expect("BARELOOP_MODEL must be set in the environment or .env");
    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Some(api_key) = env_var(&dotenv, "BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }
    model
}

pub fn add_tool_definition() -> ToolDefinition {
    ToolDefinition {
        name: "add".to_owned(),
        description: "Adds two integers and returns the sum".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::parse_dotenv;

    #[test]
    fn parses_dotenv_entries() {
        let vars = parse_dotenv(
            "
            # comment
            BARELOOP_BASE_URL=http://localhost:11434/v1
            export BARELOOP_MODEL=\"llama3.2\"
            BARELOOP_API_KEY='sk-test'
            EMPTY=
            INVALID_LINE
            ",
        );
        assert_eq!(
            vars.get("BARELOOP_BASE_URL").map(String::as_str),
            Some("http://localhost:11434/v1")
        );
        assert_eq!(
            vars.get("BARELOOP_MODEL").map(String::as_str),
            Some("llama3.2")
        );
        assert_eq!(
            vars.get("BARELOOP_API_KEY").map(String::as_str),
            Some("sk-test")
        );
        assert_eq!(vars.get("EMPTY").map(String::as_str), Some(""));
        assert!(!vars.contains_key("INVALID_LINE"));
    }
}
