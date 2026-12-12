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
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AgentConfig {
    /// Instructions that frame every request. None are sent if `None`.
    pub system_prompt: Option<String>,
    /// Upper bound on tokens generated per reply; the provider default applies
    /// if `None`.
    pub max_tokens: Option<u32>,
    /// Sampling temperature; the provider default applies if `None`.
    pub temperature: Option<f32>,
}
