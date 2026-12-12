//! The set of tools an agent can use, and how a call is dispatched to one.

use std::fmt;

use crate::model::{Message, ToolArguments, ToolCall, ToolDefinition};

use super::{RegistryError, Tool};

/// A collection of tools, looked up by the name the model uses.
///
/// Tools are kept in registration order so the definitions are always sent to
/// the model in the same order, which keeps requests reproducible.
#[derive(Default)]
pub struct ToolRegistry {
    entries: Vec<Entry>,
}

struct Entry {
    definition: ToolDefinition,
    tool: Box<dyn Tool>,
}

impl ToolRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tool.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError::DuplicateName`] if a tool with the same name
    /// is already registered. The registry is left unchanged.
    pub fn register(&mut self, tool: impl Tool + 'static) -> Result<(), RegistryError> {
        let definition = tool.definition();
        if self.entry(&definition.name).is_some() {
            return Err(RegistryError::DuplicateName(definition.name));
        }
        self.entries.push(Entry {
            definition,
            tool: Box::new(tool),
        });
        Ok(())
    }

    /// The definitions to offer the model, in registration order.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.entries
            .iter()
            .map(|entry| entry.definition.clone())
            .collect()
    }

    /// Whether no tool is registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Runs the tool a model asked for and returns the message that answers
    /// the call.
    ///
    /// This never fails. A model that asks for a tool that does not exist,
    /// writes malformed arguments, or hits a failing tool has made a mistake
    /// it can recover from if it is told, so each case becomes a tool result
    /// that starts with `error:` and says what went wrong. Models, especially
    /// small ones, make these mistakes often; ending the run on them would
    /// make agents brittle.
    pub async fn execute(&self, call: &ToolCall) -> Message {
        Message::tool(call.id.clone(), self.run(call).await)
    }

    async fn run(&self, call: &ToolCall) -> String {
        let Some(entry) = self.entry(&call.name) else {
            return format!(
                "error: unknown tool `{}`; available tools: {}",
                call.name,
                self.names()
            );
        };
        let arguments = match &call.arguments {
            ToolArguments::Valid(arguments) => arguments.clone(),
            ToolArguments::Invalid { error, .. } => {
                return format!("error: invalid arguments for `{}`: {error}", call.name);
            }
        };
        match entry.tool.call(arguments).await {
            Ok(output) => output,
            Err(error) => format!("error: {error}"),
        }
    }

    fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| entry.definition.name == name)
    }

    fn names(&self) -> String {
        let names: Vec<_> = self
            .entries
            .iter()
            .map(|entry| entry.definition.name.as_str())
            .collect();
        if names.is_empty() {
            "none".to_owned()
        } else {
            names.join(", ")
        }
    }
}

impl fmt::Debug for ToolRegistry {
    // `dyn Tool` is not `Debug`; the names are what matters when debugging.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolRegistry")
            .field("tools", &self.names())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::tool::{ToolError, ToolFuture, parse_arguments};

    /// Adds two integers; fails on overflow.
    struct Add;

    #[derive(Deserialize)]
    struct AddInput {
        a: i64,
        b: i64,
    }

    impl Tool for Add {
        fn definition(&self) -> ToolDefinition {
            definition("add")
        }

        fn call(&self, arguments: Map<String, Value>) -> ToolFuture<'_> {
            Box::pin(async move {
                let AddInput { a, b } = parse_arguments(arguments)?;
                a.checked_add(b)
                    .map(|sum| sum.to_string())
                    .ok_or_else(|| ToolError::new("the sum overflows"))
            })
        }
    }

    /// A tool that only has a name, for registration tests.
    struct Named(&'static str);

    impl Tool for Named {
        fn definition(&self) -> ToolDefinition {
            definition(self.0)
        }

        fn call(&self, _arguments: Map<String, Value>) -> ToolFuture<'_> {
            Box::pin(async { Ok(String::new()) })
        }
    }

    fn definition(name: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.to_owned(),
            description: String::new(),
            parameters: json!({"type": "object"}),
        }
    }

    fn registry() -> ToolRegistry {
        let mut registry = ToolRegistry::new();
        registry.register(Add).unwrap();
        registry
    }

    fn call(name: &str, raw_arguments: &str) -> ToolCall {
        ToolCall {
            id: "call_1".to_owned(),
            name: name.to_owned(),
            arguments: ToolArguments::parse(raw_arguments),
        }
    }

    #[test]
    fn lists_definitions_in_registration_order() {
        let mut registry = ToolRegistry::new();
        registry.register(Named("b")).unwrap();
        registry.register(Named("a")).unwrap();

        let names: Vec<_> = registry
            .definitions()
            .into_iter()
            .map(|definition| definition.name)
            .collect();

        assert_eq!(names, ["b", "a"]);
    }

    #[test]
    fn rejects_a_second_tool_with_the_same_name() {
        let mut registry = registry();

        let error = registry.register(Add).unwrap_err();

        assert_eq!(error, RegistryError::DuplicateName("add".to_owned()));
        assert_eq!(registry.definitions().len(), 1);
    }

    #[test]
    fn a_new_registry_is_empty() {
        assert!(ToolRegistry::new().is_empty());
        assert!(!registry().is_empty());
    }

    #[tokio::test]
    async fn runs_the_requested_tool_and_answers_the_call_by_id() {
        let message = registry()
            .execute(&call("add", r#"{"a": 1, "b": 2}"#))
            .await;

        assert_eq!(message, Message::tool("call_1", "3"));
    }

    #[tokio::test]
    async fn reports_an_unknown_tool_and_lists_the_available_ones() {
        let message = registry().execute(&call("subtract", "{}")).await;

        assert_eq!(
            message,
            Message::tool(
                "call_1",
                "error: unknown tool `subtract`; available tools: add"
            )
        );
    }

    #[tokio::test]
    async fn reports_an_unknown_tool_when_the_registry_is_empty() {
        let message = ToolRegistry::new().execute(&call("add", "{}")).await;

        assert_eq!(
            message.content(),
            Some("error: unknown tool `add`; available tools: none")
        );
    }

    #[tokio::test]
    async fn reports_malformed_arguments_without_running_the_tool() {
        let message = registry().execute(&call("add", r#"{"a": 1"#)).await;

        let content = message.content().unwrap();
        assert!(
            content.starts_with("error: invalid arguments for `add`: arguments are not valid JSON"),
            "{content}"
        );
    }

    #[tokio::test]
    async fn reports_arguments_that_do_not_fit_the_tool() {
        let message = registry().execute(&call("add", r#"{"a": 1}"#)).await;

        let content = message.content().unwrap();
        assert!(
            content.starts_with("error: invalid arguments: "),
            "{content}"
        );
        assert!(content.contains("missing field `b`"), "{content}");
    }

    #[tokio::test]
    async fn reports_a_failing_tool_as_a_result() {
        let arguments = format!(r#"{{"a": {}, "b": 1}}"#, i64::MAX);

        let message = registry().execute(&call("add", &arguments)).await;

        assert_eq!(message, Message::tool("call_1", "error: the sum overflows"));
    }

    #[test]
    fn debug_output_lists_tool_names() {
        assert_eq!(
            format!("{:?}", registry()),
            r#"ToolRegistry { tools: "add" }"#
        );
    }
}
