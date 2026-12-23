//! Streams one prompt from any OpenAI-compatible server as text arrives.
//!
//! ```text
//! # Local Ollama, no key needed
//! BARELOOP_BASE_URL=http://localhost:11434/v1 BARELOOP_MODEL=llama3.2 \
//!     cargo run --example stream -- "why is the sky blue?"
//!
//! # Hosted provider
//! BARELOOP_BASE_URL=https://api.openai.com/v1 BARELOOP_MODEL=gpt-4o-mini \
//!     BARELOOP_API_KEY=sk-... cargo run --example stream -- "why is the sky blue?"
//! ```

use std::io::Write;
use std::process::ExitCode;

use bareloop::model::{
    CompletionRequest, Message, Model, StreamEvent, providers::OpenAiCompatibleModel,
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
        eprintln!("usage: cargo run --example stream -- <prompt>");
        return ExitCode::FAILURE;
    }

    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Ok(api_key) = std::env::var("BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }
    let request = CompletionRequest::new(vec![Message::user(prompt)]);

    let result = model
        .complete_stream(&request, |event| {
            let StreamEvent::TextDelta(text) = event;
            print!("{text}");
            let _ = std::io::stdout().flush();
        })
        .await;

    match result {
        Ok(_) => {
            println!();
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("\nerror: {error}");
            ExitCode::FAILURE
        }
    }
}
