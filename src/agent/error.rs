//! The error type of the agent layer.

use crate::model::ModelError;

/// Everything that can go wrong when running an [`Agent`](super::Agent).
///
/// Besides model failures it carries the failures of the agent loop itself,
/// which a model error type could not express.
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    /// The model call failed.
    #[error("model call failed")]
    Model(#[from] ModelError),
    /// The model was still asking for tools after the allowed number of calls.
    #[error("model still asked for tools after {0} iterations")]
    MaxIterations(u32),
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

    #[test]
    fn max_iterations_error_says_how_many_iterations_were_allowed() {
        assert_eq!(
            AgentError::MaxIterations(3).to_string(),
            "model still asked for tools after 3 iterations"
        );
    }
}
