//! The error types of the tool layer.

/// A tool failed to do what the model asked.
///
/// A tool error is never fatal to an agent. It is the text the model will read
/// as the tool's result, so write it for the model: say what went wrong and,
/// when you can, how to fix the call.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ToolError(String);

impl ToolError {
    /// Creates an error from the message the model will see.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// A [`ToolRegistry`](super::ToolRegistry) could not accept a tool.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    /// Two tools share a name, so a call to it would be ambiguous.
    #[error("a tool named `{0}` is already registered")]
    DuplicateName(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_error_displays_exactly_the_message_it_was_given() {
        assert_eq!(
            ToolError::new("file not found").to_string(),
            "file not found"
        );
    }

    #[test]
    fn duplicate_name_error_names_the_tool() {
        let error = RegistryError::DuplicateName("add".to_owned());
        assert_eq!(
            error.to_string(),
            "a tool named `add` is already registered"
        );
    }
}
