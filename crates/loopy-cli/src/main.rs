mod bench;
mod common;
mod compare;
mod glimmer;
mod inspect;
mod models;
mod pack;
mod reference;
mod run;
mod serve;
mod sys;

use clap::{Parser, Subcommand, ValueEnum};

/// Loopy: high-throughput local LLM inference engine for CUDA and Apple Silicon Metal.
#[derive(Debug, Parser)]
#[command(
    name = "loopy",
    version,
    about = "Run local language models on NVIDIA CUDA or Apple Silicon",
    after_help = "Get started:\n  loopy models\n  loopy pull gemma4-26b\n  loopy serve gemma4-26b --parallel 1\n\nFor terminal chat, use loopy run gemma4-26b --chat."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// List cached models, download sizes and built-in names.
    Models(models::ModelsArgs),
    /// Download a model by name, hf:// URI or URL.
    Pull(models::PullArgs),
    /// Chat in the terminal or run one prompt.
    #[command(after_help = "Examples:\n  loopy run gemma4-26b --chat\n  loopy run gemma4-26b --chat-template -p 'Explain gravity.'")]
    Run(run::RunArgs),
    /// Start the web UI and OpenAI and Anthropic APIs.
    #[command(after_help = "Open http://127.0.0.1:8080 after startup. On macOS, serve a Gemma model.\nExample: loopy serve gemma4-26b --parallel 1")]
    Serve(serve::ServeArgs),
    /// Show GGUF metadata and memory estimates.
    Inspect(inspect::InspectArgs),
    /// Build or inspect a .lpack weight cache.
    Pack(pack::PackArgs),
    /// Measure prefill and decode throughput.
    Bench(bench::BenchArgs),
    /// Compare throughput with llama.cpp.
    Compare(compare::CompareArgs),
    /// Check Qwen4 or Inkling 2 against high-precision inference.
    Reference(reference::ReferenceArgs),
}

/// Speculative decoding strategy shared across run, serve, and bench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecArg {
    Auto,
    Mtp,
    Suffix,
    Off,
}

impl SpecArg {
    pub fn as_str(self) -> &'static str {
        match self {
            SpecArg::Auto => "auto",
            SpecArg::Mtp => "mtp",
            SpecArg::Suffix => "suffix",
            SpecArg::Off => "off",
        }
    }
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Pull(args) => models::execute_pull(args),
        Commands::Models(args) => models::execute_models(args),
        Commands::Inspect(args) => inspect::execute(args),
        Commands::Run(args) => run::execute(args),
        Commands::Serve(args) => serve::execute(args),
        Commands::Bench(args) => bench::execute(args),
        Commands::Compare(args) => compare::execute(args),
        Commands::Pack(args) => pack::execute(args),
        Commands::Reference(args) => reference::execute(args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_and_serve_accept_one_model_and_an_optional_assistant() {
        for command in ["run", "serve"] {
            for model in [vec!["gemma4"], vec!["-m", "gemma4"], vec!["--model", "gemma4"]] {
                let cli = Cli::try_parse_from(
                    ["loopy", command].into_iter().chain(model).chain(["--assistant", "gemma4-mtp"]),
                ).unwrap();
                let (input, assistant) = match cli.command {
                    Commands::Run(args) => (args.model, args.assistant),
                    Commands::Serve(args) => (args.model, args.assistant),
                    _ => unreachable!(),
                };
                assert_eq!(input.raw(), std::path::Path::new("gemma4"));
                assert_eq!(assistant.as_deref(), Some(std::path::Path::new("gemma4-mtp")));
            }
            assert!(Cli::try_parse_from(["loopy", command]).is_err());
            assert!(Cli::try_parse_from(["loopy", command, "one", "-m", "two"]).is_err());
        }
        assert!(Cli::try_parse_from(["loopy", "run", "gemma4", "--chat", "-p", "hi"]).is_err());
    }

    #[test]
    fn parses_all_subcommands() {
        let c1 = Cli::try_parse_from(["loopy", "inspect", "model.gguf", "--json"]).unwrap();
        assert!(matches!(c1.command, Commands::Inspect(_)));

        let c2 = Cli::try_parse_from([
            "loopy",
            "run",
            "--model",
            "model.gguf",
            "--assistant",
            "mtp.gguf",
            "--prompt",
            "hi",
            "--chat-template",
            "--max-tokens",
            "128",
            "--temp",
            "0.6",
            "--top-k",
            "40",
            "--top-p",
            "0.9",
            "--spec",
            "mtp",
            "--draft-len",
            "3",
            "--profile",
            "--fp16-acc",
            "--dump-tokens-json",
            "out.json",
        ])
        .unwrap();
        assert!(matches!(c2.command, Commands::Run(_)));

        let c3 = Cli::try_parse_from([
            "loopy", "serve", "--model", "m.gguf", "--port", "9090", "--host", "0.0.0.0",
        ])
        .unwrap();
        assert!(matches!(c3.command, Commands::Serve(_)));

        let c3b = Cli::try_parse_from([
            "loopy",
            "serve",
            "qwen4-35b",
            "--api-key",
            "secret",
            "--ctx-size",
            "8192",
            "--no-ui",
        ])
        .unwrap();
        assert!(matches!(c3b.command, Commands::Serve(_)));

        let c7 = Cli::try_parse_from(["loopy", "pull", "qwen4-35b", "--dry-run"]).unwrap();
        assert!(matches!(c7.command, Commands::Pull(_)));

        let c8 = Cli::try_parse_from(["loopy", "models", "--json"]).unwrap();
        assert!(matches!(c8.command, Commands::Models(_)));

        let c4 = Cli::try_parse_from([
            "loopy",
            "bench",
            "--model",
            "m.gguf",
            "--prompts-json",
            "bench/prompts.json",
            "--spec",
            "suffix",
            "--batch",
            "4,8",
            "--no-pack",
            "--draft-conf",
            "0.7",
            "--draft-shortlist",
            "8192",
            "--json",
            "--profile",
        ])
        .unwrap();
        assert!(matches!(c4.command, Commands::Bench(_)));

        let c5 = Cli::try_parse_from(["loopy", "compare", "--cached"]).unwrap();
        assert!(matches!(c5.command, Commands::Compare(_)));

        let c6 = Cli::try_parse_from(["loopy", "pack", "model.gguf", "--force", "--json"]).unwrap();
        assert!(matches!(c6.command, Commands::Pack(_)));

        let c_lora = Cli::try_parse_from([
            "loopy",
            "run",
            "model.gguf",
            "--lora",
            "adapter.gguf",
            "--lora-scale",
            "0.75",
            "-p",
            "hi",
        ])
        .unwrap();
        match c_lora.command {
            Commands::Run(args) => {
                assert_eq!(args.lora.as_deref(), Some(std::path::Path::new("adapter.gguf")));
                assert_eq!(args.lora_scale, 0.75);
            }
            _ => unreachable!(),
        }
        assert!(Cli::try_parse_from([
            "loopy",
            "run",
            "model.gguf",
            "--lora-scale",
            "0.5",
            "-p",
            "hi",
        ])
        .is_err());
        assert!(Cli::try_parse_from([
            "loopy",
            "run",
            "model.gguf",
            "--lora",
            "adapter.gguf",
            "--lora-scale",
            "-0.5",
            "-p",
            "hi",
        ])
        .is_ok());
    }
}
