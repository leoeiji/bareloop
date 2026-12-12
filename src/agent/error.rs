//! The error type of the agent layer.

use crate::model::ModelError;

/// Everything that can go wrong when running an [`Agent`](super::Agent).
///
/// It has a single variant for now. It exists as its own type so that the
/// agent loop can add failures of its own without changing the signature of
/// [`Agent::run`](super::Agent::run).
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    /// The model call failed.
    #[error("model call failed")]
    Model(#[from] ModelError),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_the_model_error_as_source() {
        let error = AgentError::from(ModelError::NoChoices);
        assert!(std::error::Error::source(&error).is_some());
        assert_eq!(error.to_string(), "model call failed");
    }
}
