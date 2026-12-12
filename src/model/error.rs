//! The error type shared by every model adapter.

/// Everything that can go wrong when talking to a model.
///
/// The variants separate failures by what a caller can do about them:
/// [`Transport`](Self::Transport) is usually worth retrying, while
/// [`Api`](Self::Api) with a 4xx status usually is not.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// The request never produced a response (DNS, TLS, timeout, ...).
    #[error("failed to send request to the model provider")]
    Transport(#[source] reqwest::Error),
    /// The provider answered with a non-success status.
    #[error("model provider returned status {status}: {message}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Error message reported by the provider, or the raw body.
        message: String,
    },
    /// The provider answered successfully but the body was not what we expect.
    #[error("failed to parse model provider response")]
    InvalidResponse(#[source] serde_json::Error),
    /// The response parsed but contained no choice to read a reply from.
    #[error("model provider response contained no choices")]
    NoChoices,
    /// The model declined to answer.
    #[error("model refused to answer: {0}")]
    Refused(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_error_message_includes_status_and_provider_message() {
        let error = ModelError::Api {
            status: 401,
            message: "bad key".to_owned(),
        };
        assert_eq!(
            error.to_string(),
            "model provider returned status 401: bad key"
        );
    }

    #[test]
    fn refusal_message_includes_the_reason() {
        let error = ModelError::Refused("cannot help".to_owned());
        assert_eq!(error.to_string(), "model refused to answer: cannot help");
    }

    #[test]
    fn invalid_response_exposes_the_parse_error_as_source() {
        let parse_error = serde_json::from_str::<u32>("x").unwrap_err();
        let error = ModelError::InvalidResponse(parse_error);
        assert!(std::error::Error::source(&error).is_some());
    }
}
