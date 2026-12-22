//! Settings fixed when an [`Agent`](super::Agent) is created.

/// Configuration for an [`Agent`](super::Agent).
///
/// A plain struct with public fields: build it with struct update syntax and
/// let [`Default`] fill in what you do not care about.
///
/// ```
/// use bareloop::agent::AgentConfig;
///
/// let config = AgentConfig {
///     system_prompt: Some("You are concise.".to_owned()),
///     ..AgentConfig::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct AgentConfig {
    /// Instructions that frame every request. None are sent if `None`.
    pub system_prompt: Option<String>,
    /// Upper bound on tokens generated per reply; the provider default applies
    /// if `None`.
    pub max_tokens: Option<u32>,
    /// Sampling temperature; the provider default applies if `None`.
    pub temperature: Option<f64>,
    /// Nucleus sampling cutoff; the provider default applies if `None`.
    pub top_p: Option<f64>,
    /// Top-k sampling limit; the provider default applies if `None`.
    ///
    /// Not part of the official OpenAI Chat Completions API.
    pub top_k: Option<u32>,
    /// Upper bound on model calls in one [`run`](super::Agent::run).
    ///
    /// A safety brake: an agent that keeps asking for tools would otherwise
    /// loop, and pay, forever. The default suits short tasks; raise it for
    /// work that needs many steps.
    pub max_iterations: u32,
}

/// Default for [`AgentConfig::max_iterations`].
const DEFAULT_MAX_ITERATIONS: u32 = 10;

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            system_prompt: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            max_iterations: DEFAULT_MAX_ITERATIONS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_allows_ten_iterations_and_leaves_the_rest_to_the_provider() {
        let config = AgentConfig::default();
        assert_eq!(config.max_iterations, 10);
        assert_eq!(config.system_prompt, None);
        assert_eq!(config.max_tokens, None);
        assert_eq!(config.temperature, None);
        assert_eq!(config.top_p, None);
        assert_eq!(config.top_k, None);
    }
}
