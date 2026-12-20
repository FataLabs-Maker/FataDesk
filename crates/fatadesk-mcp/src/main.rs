use fatadesk_core::{guard, mock_model, Observation};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn reply(id: Value, result: Value) {
    println!("{}", json!({"jsonrpc": "2.0", "id": id, "result": result}));
    let _ = io::stdout().flush();
}

fn error(id: Value, code: i64, message: &str) {
    println!(
        "{}",
        json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
    );
    let _ = io::stdout().flush();
}

fn main() {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        match request.get("method").and_then(Value::as_str) {
            Some("initialize") => reply(
                id,
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fatadesk", "version": "0.1.0"}
                }),
            ),
            Some("notifications/initialized") => {}
            Some("tools/list") => reply(
                id,
                json!({"tools": [{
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
                }]}),
            ),
            Some("tools/call") => {
                let params = request.get("params").cloned().unwrap_or(Value::Null);
                if params.get("name").and_then(Value::as_str) != Some("fatadesk_decide") {
                    error(id, -32602, "unknown tool");
                    continue;
                }
                let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
                let confirmed = arguments
                    .get("confirmed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let observation: Observation = match arguments
                    .get("observation")
                    .cloned()
                    .ok_or_else(|| "observation wajib ada".to_string())
                    .and_then(|value| {
                        serde_json::from_value(value).map_err(|e| e.to_string())
                    }) {
                    Ok(observation) => observation,
                    Err(message) => {
                        error(id, -32602, &message);
                        continue;
                    }
                };
                let output = mock_model(&observation);
                let guard_result = guard(&observation, &output, confirmed, 0.70);
                let payload = json!({
                    "model": output,
                    "guard": match &guard_result {
                        Ok(decision) => json!({"ok": true, "decision": format!("{:?}", decision)}),
                        Err(err) => json!({"ok": false, "error": err.to_string()}),
                    },
                    "executed": false
                });
                reply(
                    id,
                    json!({"content": [{"type": "text", "text": payload.to_string()}]}),
                );
            }
            _ => error(id, -32601, "unknown method"),
        }
    }
}
