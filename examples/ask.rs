//! Sends one prompt to any OpenAI-compatible server and prints the reply.
//!
//! ```text
//! # Local Ollama, no key needed
//! BARELOOP_BASE_URL=http://localhost:11434/v1 BARELOOP_MODEL=llama3.2 \
//!     cargo run --example ask -- "why is the sky blue?"
//!
//! # Hosted provider
//! BARELOOP_BASE_URL=https://api.openai.com/v1 BARELOOP_MODEL=gpt-4o-mini \
//!     BARELOOP_API_KEY=sk-... cargo run --example ask -- "why is the sky blue?"
//! ```

use std::process::ExitCode;

use bareloop::model::{
    CompletionRequest, Message, Model, providers::openai_compatible::OpenAiCompatibleModel,
};

#[tokio::main]
async fn main() -> ExitCode {
    let (Ok(base_url), Ok(model_name)) = (
        std::env::var("BARELOOP_BASE_URL"),
        std::env::var("BARELOOP_MODEL"),
    ) else {
        eprintln!("error: BARELOOP_BASE_URL and BARELOOP_MODEL must be set");
        return ExitCode::FAILURE;
    };
    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    if prompt.is_empty() {
        eprintln!("usage: cargo run --example ask -- <prompt>");
        return ExitCode::FAILURE;
    }

    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Ok(api_key) = std::env::var("BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }
    let request = CompletionRequest::new(vec![Message::user(prompt)]);

    match model.complete(&request).await {
        Ok(completion) => {
            println!("{}", completion.message.text());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
