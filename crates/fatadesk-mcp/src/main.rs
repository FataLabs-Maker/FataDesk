//! FataDesk MCP server (stdio, JSON-RPC).
//!
//! Tools:
//! - `fatadesk_decide`: decision only, never executes (unchanged).
//! - `fatadesk_execute`: one real agent step (observe -> brain -> guard
//!   -> human confirmation -> adapter execute -> observe again), using
//!   the same `fatadesk-agent` loop as the CLI. It exists only when the
//!   server is started with `--allow-execute` (or
//!   `FATADESK_MCP_ALLOW_EXECUTE=1`); by default it is absent and calls
//!   are refused. Dangerous/confirm actions require a human at the
//!   server's own terminal (`/dev/tty`) or, with `--overlay`, in the
//!   graphical overlay — never approval from the calling MCP client, so
//!   an agent cannot approve its own dangerous action. Password targets
//!   are rejected by the guard/adapters, and the emergency stop file
//!   (`FATADESK_EMERGENCY_STOP_FILE`) plus local history
//!   (`FATADESK_HISTORY`) apply exactly as in the CLI.
//!
//! Brain selection mirrors the CLI: mock by default (adapter testing),
//! local Fata-Action with `--model`/`--tokenizer`, or a user-chosen
//! external model with `--external` (API key from the environment only).

use fatadesk_agent::run_step;
use fatadesk_core::{guard, mock_model, ModelOutput, Observation};
use fatadesk_external::{predict_or_abstain, ExternalConfig};
use fatadesk_model::{OnnxModel, PointerMode};
use fatadesk_ui::{
    overlay_confirm_outcome, terminal_confirm, EmergencyStop, LocalHistory, OverlayOutcome,
};
use serde_json::{json, Value};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Debug, Default)]
struct Config {
    allow_execute: bool,
    overlay: bool,
    model_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    external: bool,
    external_base_url: Option<String>,
    external_model: Option<String>,
}

fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut config = Config {
        // Execution is opt-in at server start; the env var is an explicit
        // operator choice, never set by an MCP client.
        allow_execute: env::var("FATADESK_MCP_ALLOW_EXECUTE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false),
        model_path: env::var_os("FATADESK_MODEL").map(PathBuf::from),
        tokenizer_path: env::var_os("FATADESK_TOKENIZER").map(PathBuf::from),
        ..Config::default()
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut next = |name: &str| iter.next().cloned().ok_or(format!("{name} requires a value"));
        match arg.as_str() {
            "--allow-execute" => config.allow_execute = true,
            "--overlay" => config.overlay = true,
            "--external" => config.external = true,
            "--external-base-url" => config.external_base_url = Some(next(arg)?),
            "--external-model" => config.external_model = Some(next(arg)?),
            "--model" => config.model_path = Some(PathBuf::from(next(arg)?)),
            "--tokenizer" => config.tokenizer_path = Some(PathBuf::from(next(arg)?)),
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    if config.external && config.model_path.is_some() {
        return Err("--external and --model are mutually exclusive".to_string());
    }
    Ok(config)
}

struct Server {
    config: Config,
    external_config: Option<ExternalConfig>,
    onnx_model: Option<OnnxModel>,
    emergency: EmergencyStop,
    history: LocalHistory,
    history_path: PathBuf,
}

impl Server {
    fn predict(&mut self, observation: &Observation) -> Result<ModelOutput, String> {
        if let Some(config) = &self.external_config {
            let (output, error) = predict_or_abstain(config, observation);
            if let Some(error) = error {
                eprintln!("{error}; abstaining instead of executing");
            }
            return Ok(output);
        }
        match &mut self.onnx_model {
            Some(model) => model.predict(observation).map_err(|e| e.to_string()),
            None => Ok(mock_model(observation)),
        }
    }

    fn tools(&self) -> Value {
        let mut tools = vec![json!({
            "name": "fatadesk_decide",
            "description": "Decide a desktop action from an element observation. Does not execute clicks; dangerous actions still require user confirmation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "observation": {"type": "object"},
                    "confirmed": {"type": "boolean", "default": false}
                },
                "required": ["observation"]
            }
        })];
        if self.config.allow_execute {
            tools.push(json!({
                "name": "fatadesk_execute",
                "description": "Run one real desktop agent step: observe the foreground window, decide with the configured brain, apply the safety guard, ask a human at the server terminal/overlay to confirm dangerous actions, then click/type through the platform adapter. The calling client cannot approve dangerous actions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "locale": {"type": "string", "default": "id"}
                    },
                    "required": ["command"]
                }
            }));
        }
        json!({ "tools": tools })
    }

    fn execute(&mut self, arguments: &Value) -> Result<Value, String> {
        if !self.config.allow_execute {
            return Err(
                "execution is disabled; start the server with --allow-execute to enable it"
                    .to_string(),
            );
        }
        let command = arguments
            .get("command")
            .and_then(Value::as_str)
            .filter(|c| !c.trim().is_empty())
            .ok_or("command is required")?
            .to_string();
        let locale = arguments
            .get("locale")
            .and_then(Value::as_str)
            .unwrap_or("id")
            .to_string();
        if let Ok(stop_file) = env::var("FATADESK_EMERGENCY_STOP_FILE") {
            if PathBuf::from(&stop_file).exists() {
                self.emergency.stop();
            }
        }
        let overlay = self.config.overlay;
        let history_path = self.history_path.clone();
        let emergency_clone = self.emergency.clone();
        let mut confirmer = |text: &str| -> bool {
            if overlay {
                match overlay_confirm_outcome(text, Some(&history_path), &emergency_clone) {
                    OverlayOutcome::Approved => true,
                    OverlayOutcome::Rejected => false,
                    // Overlay could not be shown: human terminal fallback.
                    OverlayOutcome::Unavailable => terminal_confirm(text),
                }
            } else {
                // Human at the server terminal, never the MCP client.
                terminal_confirm(text)
            }
        };
        let Server {
            external_config,
            onnx_model,
            emergency,
            history,
            ..
        } = self;
        let mut brain = |observation: &Observation| -> Result<ModelOutput, String> {
            if let Some(config) = external_config {
                let (output, error) = predict_or_abstain(config, observation);
                if let Some(error) = error {
                    eprintln!("{error}; abstaining instead of executing");
                }
                return Ok(output);
            }
            match onnx_model {
                Some(model) => model.predict(observation).map_err(|e| e.to_string()),
                None => Ok(mock_model(observation)),
            }
        };
        #[cfg(target_os = "linux")]
        let report = {
            let adapter = fatadesk_linux::AtspiLinuxAdapter::default();
            run_step(
                &adapter,
                &command,
                &locale,
                &mut brain,
                &mut confirmer,
                emergency,
                Some(history),
            )
        };
        #[cfg(windows)]
        let report = {
            let adapter = fatadesk_windows::UiaWindowsAdapter;
            run_step(
                &adapter,
                &command,
                &locale,
                &mut brain,
                &mut confirmer,
                emergency,
                Some(history),
            )
        };
        #[cfg(not(any(target_os = "linux", windows)))]
        let report = return Err("execution is only available on Linux and Windows".to_string());
        Ok(json!({
            "executed": report.executed,
            "decision": report.decision.map(|d| format!("{d:?}")),
            "reason": report.reason,
            "model": report.output,
            "observed": report.observation.as_ref().map(|o| json!({
                "app": o.app, "window_title": o.window_title,
                "elements": o.elements.len()
            })),
            "after": report.after.as_ref().map(|o| json!({
                "app": o.app, "window_title": o.window_title,
                "elements": o.elements.len()
            })),
        }))
    }

    fn handle(&mut self, request: &Value) -> Option<Value> {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let result = match request.get("method").and_then(Value::as_str) {
            Some("initialize") => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fatadesk", "version": "0.1.0"}
            })),
            Some("notifications/initialized") => return None,
            Some("tools/list") => Ok(self.tools()),
            Some("tools/call") => {
                let params = request.get("params").cloned().unwrap_or(Value::Null);
                let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
                match params.get("name").and_then(Value::as_str) {
                    Some("fatadesk_decide") => self.decide(&arguments),
                    Some("fatadesk_execute") => self.execute(&arguments),
                    _ => Err("unknown tool".to_string()),
                }
                .map(|payload| {
                    json!({"content": [{"type": "text", "text": payload.to_string()}]})
                })
            }
            _ => Err("unknown method".to_string()),
        };
        Some(match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(message) => {
                json!({"jsonrpc": "2.0", "id": id,
                       "error": {"code": -32602, "message": message}})
            }
        })
    }

    fn decide(&mut self, arguments: &Value) -> Result<Value, String> {
        let confirmed = arguments
            .get("confirmed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let observation: Observation = arguments
            .get("observation")
            .cloned()
            .ok_or_else(|| "observation is required".to_string())
            .and_then(|value| serde_json::from_value(value).map_err(|e| e.to_string()))?;
        let output = self.predict(&observation)?;
        let guard_result = guard(&observation, &output, confirmed, 0.70);
        Ok(json!({
            "model": output,
            "guard": match &guard_result {
                Ok(decision) => json!({"ok": true, "decision": format!("{decision:?}")}),
                Err(err) => json!({"ok": false, "error": err.to_string()}),
            },
            "executed": false
        }))
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let config = match parse_args(&args) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    let external_config = if config.external {
        match ExternalConfig::from_cli_and_env(
            config.external_base_url.clone(),
            config.external_model.clone(),
        ) {
            Ok(cfg) => {
                eprintln!(
                    "External model mode: {} at {}. Command and element labels will be \
                     sent to that endpoint (never values or passwords). Not offline \
                     or private; usage cost is yours.",
                    cfg.model, cfg.base_url
                );
                Some(cfg)
            }
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    let onnx_model = match &config.model_path {
        Some(model_path) => {
            let tokenizer_path = config
                .tokenizer_path
                .clone()
                .unwrap_or_else(|| PathBuf::from("data/generated/fata-action-tokenizer.model"));
            match OnnxModel::load(model_path, &tokenizer_path, PointerMode::default(), None) {
                Ok(model) => Some(model),
                Err(error) => {
                    eprintln!("failed to load ONNX model: {error}");
                    std::process::exit(1);
                }
            }
        }
        None => None,
    };
    if config.allow_execute {
        eprintln!(
            "fatadesk_execute enabled: dangerous actions require human confirmation \
             at this server's {}",
            if config.overlay { "overlay" } else { "terminal" }
        );
    }
    let history_path = env::var_os("FATADESK_HISTORY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fatadesk-history.jsonl"));
    let mut server = Server {
        config,
        external_config,
        onnx_model,
        emergency: EmergencyStop::default(),
        history: LocalHistory::new(&history_path),
        history_path,
    };
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(request) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Some(response) = server.handle(&request) {
            println!("{response}");
            let _ = io::stdout().flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(allow_execute: bool) -> Server {
        Server {
            config: Config {
                allow_execute,
                ..Config::default()
            },
            external_config: None,
            onnx_model: None,
            emergency: EmergencyStop::default(),
            history: LocalHistory::new("/tmp/fatadesk-mcp-test-history.jsonl"),
            history_path: PathBuf::from("/tmp/fatadesk-mcp-test-history.jsonl"),
        }
    }

    #[test]
    fn execute_tool_absent_and_refused_by_default() {
        let mut server = server(false);
        assert_eq!(server.tools()["tools"].as_array().unwrap().len(), 1);
        let response = server
            .handle(&json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "fatadesk_execute",
                           "arguments": {"command": "Klik Simpan"}}
            }))
            .unwrap();
        assert!(response["error"]["message"]
            .as_str()
            .unwrap()
            .contains("disabled"));
    }

    #[test]
    fn execute_tool_listed_only_when_enabled() {
        let server = server(true);
        let tools = server.tools();
        let names: Vec<&str> = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["fatadesk_decide", "fatadesk_execute"]);
    }

    #[test]
    fn parse_flags() {
        let config =
            parse_args(&["--allow-execute".to_string(), "--overlay".to_string()]).unwrap();
        assert!(config.allow_execute && config.overlay);
        assert!(parse_args(&["--nope".to_string()]).is_err());
    }
}
