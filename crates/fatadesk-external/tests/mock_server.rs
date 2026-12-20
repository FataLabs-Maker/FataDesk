//! Integration test against a local mock OpenAI-compatible endpoint.
//! No real API key, no network beyond 127.0.0.1, no cost.

use fatadesk_core::{guard, Decision, Element, Observation, Role};
use fatadesk_external::{predict_or_abstain, ExternalConfig};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

/// Serve `responses` (message contents) one per request; return the base
/// URL and a receiver for the raw requests the server saw.
fn mock_server(contents: Vec<String>) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for content in contents {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read headers, then the body per Content-Length.
            let mut header_end = None;
            let mut content_length = 0usize;
            loop {
                let n = stream.read(&mut chunk).unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&buf[..pos]).to_lowercase();
                        for line in headers.lines() {
                            if let Some(value) = line.strip_prefix("content-length:") {
                                content_length = value.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                }
                if let Some(end) = header_end {
                    if buf.len() >= end + content_length {
                        break;
                    }
                }
            }
            tx.send(String::from_utf8_lossy(&buf).to_string()).unwrap();
            let body = serde_json::json!({
                "choices": [{"message": {"role": "assistant", "content": content}}]
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(response.as_bytes()).unwrap();
        }
    });
    (format!("http://{addr}/v1"), rx)
}

fn observation() -> Observation {
    Observation {
        command: "Klik Simpan".into(),
        command_locale: "id".into(),
        ui_locale: Some("id".into()),
        app: "Editor".into(),
        window_title: "Dokumen".into(),
        elements: vec![
            Element {
                id: 1,
                role: Role::Button,
                label: "Simpan".into(),
                value: None,
                enabled: true,
                selected: false,
                x: 0.8,
                y: 0.9,
            },
            Element {
                id: 3,
                role: Role::PasswordField,
                label: "Kata sandi".into(),
                value: Some("rahasia-123".into()),
                enabled: true,
                selected: false,
                x: 0.5,
                y: 0.5,
            },
        ],
        history: vec![],
    }
}

#[test]
fn external_mode_works_and_garbage_abstains() {
    let (base_url, requests) = mock_server(vec![
        // 1: valid decision
        r#"{"action":"click","target_id":1,"text":null,"key":null,"risk":"safe","decision":"execute","confidence":0.95}"#
            .into(),
        // 2: garbage content
        "I think you should click Save!".into(),
        // 3: invented target
        r#"{"action":"click","target_id":999,"text":null,"key":null,"risk":"safe","decision":"execute","confidence":0.99}"#
            .into(),
    ]);
    let config = ExternalConfig::new(
        base_url,
        "mock-model".into(),
        Some("sk-mock-not-real".into()),
    )
    .unwrap();
    let obs = observation();

    let (out, error) = predict_or_abstain(&config, &obs);
    assert!(error.is_none(), "valid response errored: {error:?}");
    assert_eq!(out.target_id, Some(1));
    assert_eq!(guard(&obs, &out, false, 0.70), Ok(Decision::Execute));

    for _ in 0..2 {
        let (out, error) = predict_or_abstain(&config, &obs);
        assert!(error.is_some());
        assert_eq!(out.decision, Decision::Abstain);
        assert_eq!(out.target_id, None);
        // Abstain passes the guard as a non-execute decision.
        assert_eq!(guard(&obs, &out, false, 0.70), Ok(Decision::Abstain));
    }

    // What actually went over the wire: correct path, auth header sent to
    // the endpoint, labels present, password value absent.
    let first = requests.recv().unwrap();
    assert!(first.starts_with("POST /v1/chat/completions"), "{first}");
    assert!(first.contains("authorization: Bearer sk-mock-not-real") || first.contains("Authorization: Bearer sk-mock-not-real"));
    assert!(first.contains("Simpan"));
    assert!(!first.contains("rahasia-123"), "password value sent: {first}");
}
