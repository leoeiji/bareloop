# AGENTS.md

Guidance for humans and AI coding agents working on **bareloop**.

> **This is a living document.** Whenever we make a decision that a future
> contributor (human or agent) would otherwise have to rediscover — a
> convention, a trade-off, a rejected alternative — record it here in the same
> change that introduces it. If something in this file is out of date, fixing
> it is part of the task, not a follow-up.

## Project

bareloop is a study project for learning AI engineering from first principles,
built to be useful to others as well. Everything is written in **Rust**, and all
code, comments, docs and commit messages are in **English**.

The guiding rule: **build the AI engineering pieces ourselves.** No LLM SDKs,
agent frameworks, prompt/RAG libraries, tokenizer crates, vector databases or
similar. If the point of a component is to learn how it works, we write it.

General-purpose infrastructure crates (e.g. serialization, async runtime, HTTP,
CLI parsing, error handling) are allowed when writing them ourselves would teach
nothing about AI engineering. Every new dependency needs a one-line
justification in the [Decision log](#decision-log).

## Coding style

### General

- Rust **2024 edition**, stable toolchain only. No nightly features.
- Code must pass, with zero warnings:
  - `cargo fmt --all --check`
  - `cargo clippy --all-targets --all-features -- -D warnings`
  - `cargo test --all`
- Prefer clarity over cleverness. This is a learning codebase: a reader should
  be able to follow the idea without already knowing it.
- Small, focused modules. One concept per module; split a file when it starts
  mixing concerns, not at an arbitrary line count.
- Keep public APIs minimal. Default to private; use `pub(crate)` before `pub`.

### Naming

- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/naming.html):
  `snake_case` for items and modules, `UpperCamelCase` for types and traits,
  `SCREAMING_SNAKE_CASE` for constants.
- Use domain names, not abbreviations: `message`, `tool_call`, `completion` —
  not `msg`, `tc`, `cmpl`. Common short forms (`id`, `url`, `io`) are fine.
- Conversion methods follow the `as_` / `to_` / `into_` conventions.

### Types and design

- Make invalid states unrepresentable: prefer enums and newtypes over strings,
  booleans and loosely related `Option`s.
- Parse, don't validate: convert untrusted input (API responses, config, user
  input) into typed values at the boundary, then work with the typed values.
- Prefer composition and traits over deep generic machinery. Introduce a trait
  when there is a second implementation (or a test double), not before.
- Avoid `clone()` as a way to silence the borrow checker; restructure first.

### Construction and configuration

- Configuration is passed at construction as a plain struct with public fields
  and `Default` (`AgentConfig { system_prompt: .., ..AgentConfig::default() }`),
  not through builder chains. `with_*` methods are reserved for an optional
  collaborator that does not belong in a config struct (e.g.
  `OpenAiCompatibleModel::with_api_key`, a secret).
- Public types are re-exported from the module that owns the concept
  (`bareloop::agent::{Agent, AgentConfig}`); submodules stay private so callers
  never name `agent::config::AgentConfig`.

### Errors

- Library code returns `Result` with a typed error enum per module or crate.
  No `unwrap()` / `expect()` outside tests, except for invariants that are
  provably impossible to violate — and then `expect("reason it cannot fail")`.
- No `panic!` for recoverable conditions.
- Error messages are lowercase, without trailing punctuation, and say what
  failed (`"failed to parse tool call arguments"`).

### Unsafe

- `unsafe` is forbidden (`#![forbid(unsafe_code)]`) unless a decision log entry
  says otherwise for a specific module.

### Documentation and comments

- Every public item has a `///` doc comment. Module-level `//!` docs explain
  the concept the module implements — this is where the "AI engineering"
  learning gets written down.
- Comments explain *why*, not *what*. If code needs a comment to explain what
  it does, consider renaming or restructuring first.
- Link to the paper, spec or article an implementation is based on.

### Comments and docs in practice

Beyond the rules above, what "well commented" means here:

- Every module opens with `//!` docs covering **the concept** (what problem it
  solves, how the idea works), then a short layout section when it has
  submodules. A newcomer should learn the idea from the docs before the code.
- Public functions that can fail have a `# Errors` section; entry points of a
  module get a `no_run` doc example so the docs stay compiling.
- Add a short comment wherever the code does something surprising: a provider
  quirk, a deliberate omission, an ordering that matters. Name the provider
  behavior being worked around.
- Mark private "wire" types (mirrors of external JSON) as such, and keep them
  separate from the neutral domain types.
- Do not narrate the obvious (`// create the client`). If a comment restates
  the next line, delete it.

### Tests

- Unit tests live next to the code in a `#[cfg(test)] mod tests`.
- Integration tests go in `tests/`.
- Tests must be deterministic and must not hit the network. Anything that
  talks to a model provider goes behind a trait so it can be replaced by a fake.
- Every new module ships with its tests in the same change; no "tests later".
- Keep I/O at the edge: put parsing and building in pure functions and test
  those directly. Use a small test double of the trait (see `model::tests`)
  for code that consumes a provider.
- Cover the failure paths (bad status, malformed body, empty/missing fields),
  not just the happy path.
- Test names describe behavior: `returns_error_when_tool_is_unknown`.

### Commits

- [Conventional Commits](https://www.conventionalcommits.org/):
  `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`.
- Imperative mood, subject line ≤ 72 characters.
- One logical change per commit.

## Working on this repo (for agents)

- Read this file before starting. Follow it over your own defaults.
- Run fmt, clippy and tests before declaring a task done.
- Do not add a dependency without asking and recording it in the decision log.
- When you make or learn about a decision worth keeping, update this file in
  the same change.

## Decision log

Newest first. Each entry: date, decision, and why.

- **2026-12-22** - Replaced `examples/` with layered integration tests in
  `tests/` (`tests/common/mod.rs`, `tests/model.rs`, `tests/agent.rs`). Live
  tests are marked `#[ignore]` so `cargo test --all` stays offline and
  deterministic, and run per layer (`cargo test --test model -- --ignored`,
  `cargo test --test agent -- --ignored`) or all together
  (`cargo test --tests -- --ignored`). Configuration comes from process
  environment variables or a gitignored `.env` file (documented in
  `.env.example`), read directly in `tests/common/mod.rs` with a small
  pure-Rust parser without `std::env::set_var` (which is `unsafe` in Rust
  2024). *Why:* exercises the real API with assertions instead of manual CLI
  demos, lets each layer run independently, avoids adding a dotenv dependency,
  and keeps parallel test execution safe.

- **2026-12-22** - Streaming at the model layer (`Model::complete_stream` and
  `StreamEvent`). Exposed as a callback (`F: FnMut(StreamEvent) + Send`) that
  still returns the assembled `Completion`, with a default implementation that
  delegates to `complete` and emits the reply text once. `StreamEvent` starts
  with a single variant (`TextDelta(String)`); tool calls are accumulated by
  `index` and returned parsed in the final `Completion`. SSE parsing is built
  from scratch in a private `model::providers::sse` module using byte chunks
  from `reqwest::Response::chunk`, decoding UTF-8 only on complete `\n`-ended
  lines so multibyte characters split across chunks stay intact. `stream: true`
  is omitted from non-streaming requests; `stream_options` is not sent by
  default so strict servers never reject it, though `usage` chunks (including
  `choices: []`) are parsed if sent. *Why:* zero new dependencies, no
  `tokio::spawn`/channel machinery, keeps SSE as a provider transport detail,
  and reuses the existing `Completion` contract.

- **2026-12-22** - Sampling controls (`top_p`, `top_k`) alongside the existing
  `temperature`. Kept as flat `Option` fields on both `CompletionRequest` and
  `AgentConfig` instead of introducing a new wrapper struct. `temperature` and
  `top_p` use `Option<f64>` so values like `0.9` serialize cleanly to JSON
  without `f32` rounding noise. `top_k: Option<u32>` is not part of the official
  OpenAI Chat Completions spec, so `OpenAiCompatibleModel` omits it when `None`
  and forwards it verbatim when `Some` (for servers that accept it, such as
  vLLM, llama.cpp, Ollama and OpenRouter). No client-side range validation is
  added. *Why:* match the existing `max_tokens`/`temperature` pattern with the
  smallest change, keep JSON output exact, and keep strict OpenAI servers
  working when `top_k` is unset.

- **2026-12-12** - Agent loop. `Agent::with_tools(ToolRegistry)` attaches
  tools (an optional collaborator, hence `with_*`); without it the agent makes
  one model call per `run`, as before. `run` repeats model call, then tool
  execution, until the reply has no tool calls (it stops on the presence of
  calls, not on `finish_reason`). Calls of one reply run sequentially in the
  model's order; parallel execution is deferred. `AgentConfig::max_iterations`
  (default 10) caps model calls per `run` and is a plain `u32`, not an
  `Option`: an unbounded loop against a paid API is too easy to write by
  accident. Coding agents will need a higher value, and for long runs
  context size, not the iteration count, becomes the real limit (compaction,
  truncating tool output and external notes are future layers). Any failure
  (`Model` or `MaxIterations`) truncates the history back to its length before
  the `run`, so no assistant tool-call turn is left without its results; tools
  already executed are not undone. `run` still returns only the final
  `Completion`. *Why:* the loop is the smallest thing that makes an agent more
  than a chat, and all-or-nothing history keeps it valid for providers.

- **2026-12-12** - Tool layer (`bareloop::tool`): `Tool` trait plus
  `ToolRegistry`. Unlike `Model`, `Tool` is object-safe (a registry stores
  different tool types side by side), so `call` returns a boxed future
  (`ToolFuture`) written by hand instead of pulling in `async-trait`. A
  `ToolError` is always recoverable: it is shown to the model as the tool's
  result, never ends the run. `ToolRegistry::execute` never fails either:
  unknown tool, invalid arguments and tool errors all become a `Message::Tool`
  starting with `error:`, as plain text (no `is_error` flag on `Message::Tool`
  for now). Arguments are not validated against the JSON Schema (no validator
  dependency); tools read them with `parse_arguments` into a typed struct and
  let `serde` reject mismatches. Duplicate tool names are rejected at
  registration. *Why:* keep
  recoverable model mistakes inside the conversation, and keep the layer free
  of dependencies.

- **2026-12-11** - First agent layer: `Agent<M: Model>` owns a model and the
  conversation history; `Agent::run(input)` is one model round trip that
  appends the user and assistant turns. The history is private and read-only
  from outside, and the system prompt lives in `AgentConfig` and is prepended
  per request, so it can never be duplicated or misplaced. A failed `run` pops
  the user message, leaving the history as it was (no two user turns in a
  row). No tools at this layer: an assistant tool-call turn must be followed
  by tool results, so offering tools without executing them would produce
  histories providers reject; the agent loop adds them. Config is a struct,
  not builder chains (see Construction and configuration). `OpenAiCompatibleModel`
  is re-exported as `model::providers::OpenAiCompatibleModel` and its module is
  private. *Why:* keep the first layer small and its invariants enforced by
  types; short import paths.

- **2026-12-11** - Tool calling at the model layer. `Message` is an enum
  (`System`, `User`, `Assistant(AssistantMessage)`, `Tool`) and `Role` is gone;
  `Completion` holds an `AssistantMessage`, so it cannot hold a user turn.
  Tool-call arguments are parsed at the adapter boundary into `ToolArguments`
  (`Valid(Map)` or `Invalid { raw, error }`), in their own module. Parsing never
  fails, because malformed JSON from small models is common and an agent
  should be able to feed the error back to the model instead of dying. Invalid
  arguments keep their raw text so the history is echoed to the provider
  unchanged. Adapters set `FinishReason::ToolCalls` whenever tool calls are
  present and the server said `stop` (Ollama/vLLM quirk). `Model::complete`
  stays a single round trip: whether to run tools and call again belongs to the
  agent loop, not to this layer. *Why:* make invalid states unrepresentable and
  keep the provider layer free of agent policy.

- **2026-12-11** - Runnable demos live in `examples/`, not `src/main.rs`; the
  package is a library. *Why:* the value is the reusable code, and examples
  double as executable documentation.
- **2026-12-11** - Model adapters: provider-neutral types (`Message`,
  `CompletionRequest`, `Completion`) plus a `Model` trait with a native
  `async fn`-style method (not object-safe; use generics). Adapters keep wire
  translation in pure functions so tests never touch the network. First
  adapter: `OpenAiCompatibleModel`, for any server speaking the OpenAI Chat
  Completions format (text and tool calling; no streaming yet). The base URL is
  always supplied by the caller and the API key is optional; no vendor URL is
  hard-coded. Vendor-specific extensions get their own adapter. *Why:* the
  project targets any OpenAI-like API, and local servers need no key.
- **2026-12-11** - Dependencies: `tokio` (async runtime), `reqwest` (HTTP +
  TLS), `serde` / `serde_json` (wire formats), `thiserror` (typed errors).
  *Why:* general-purpose infrastructure; none of them implement AI logic.
- **2026-12-11** - No third-party AI engineering dependencies; general-purpose
  infrastructure crates allowed with justification. *Why:* the project exists
  to learn how these components work.
- **2026-12-11** - Rust (2024 edition, stable), English throughout. *Why:*
  project goal; a single language keeps the codebase coherent and shareable.
- **2026-12-11** - `AGENTS.md` is the single source of truth for conventions;
  `CLAUDE.md` only imports it. *Why:* one place to keep updated, readable by
  any coding agent.
