//! A terminal chat: the agent remembers what was said earlier.
//!
//! Type a message and press enter; an empty line (or Ctrl-D) quits.
//!
//! ```text
//! BARELOOP_BASE_URL=http://localhost:11434/v1 BARELOOP_MODEL=llama3.2 \
//!     cargo run --example chat
//! ```

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use bareloop::agent::{Agent, AgentConfig};
use bareloop::model::providers::OpenAiCompatibleModel;

#[tokio::main]
async fn main() -> ExitCode {
    let (Ok(base_url), Ok(model_name)) = (
        std::env::var("BARELOOP_BASE_URL"),
        std::env::var("BARELOOP_MODEL"),
    ) else {
        eprintln!("error: BARELOOP_BASE_URL and BARELOOP_MODEL must be set");
        return ExitCode::FAILURE;
    };

    let mut model = OpenAiCompatibleModel::new(base_url, model_name);
    if let Ok(api_key) = std::env::var("BARELOOP_API_KEY") {
        model = model.with_api_key(api_key);
    }
    let mut agent = Agent::new(
        model,
        AgentConfig {
            system_prompt: Some("You are a concise assistant.".to_owned()),
            ..AgentConfig::default()
        },
    );

    let stdin = io::stdin();
    loop {
        print!("you> ");
        // Flush so the prompt shows before we block on input.
        let _ = io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        match agent.run(line).await {
            Ok(reply) => println!("agent> {}", reply.message.text()),
            Err(error) => eprintln!("error: {error}"),
        }
    }
    println!("({} messages in the history)", agent.history().len());
    ExitCode::SUCCESS
}
