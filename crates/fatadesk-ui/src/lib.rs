//! Overlay state, confirmation, local history, and emergency stop.
//!
//! Native Windows/Linux graphical rendering comes later; the safety logic
//! and displayed text are tested here so the graphical UI cannot change
//! the rules.

use fatadesk_core::{Decision, ModelOutput, Observation, Risk};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct EmergencyStop {
    stopped: Arc<AtomicBool>,
}

impl EmergencyStop {
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
    pub fn reset(&self) {
        self.stopped.store(false, Ordering::SeqCst);
    }
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub timestamp_unix: u64,
    pub command: String,
    pub app: String,
    pub action: String,
    pub target_label: Option<String>,
    pub decision: String,
    pub result: String,
}

pub struct LocalHistory {
    path: PathBuf,
}

impl LocalHistory {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn append(&self, entry: &HistoryEntry) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(file, "{}", serde_json::to_string(entry).map_err(io::Error::other)?)
    }

    pub fn read_all(&self) -> io::Result<Vec<HistoryEntry>> {
        if !self.path.exists() {
            return Ok(vec![]);
        }
        fs::read_to_string(&self.path)?
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).map_err(io::Error::other))
            .collect()
    }

    pub fn clear(&self) -> io::Result<()> {
        if self.path.exists() {
            fs::remove_file(&self.path)?;
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayState {
    pub command: String,
    pub step: String,
    pub target_label: Option<String>,
    pub confidence_percent: u8,
    pub risk: Risk,
    pub decision: Decision,
    pub stopped: bool,
}

impl OverlayState {
    pub fn from_decision(
        observation: &Observation,
        output: &ModelOutput,
        stopped: bool,
    ) -> Self {
        let target_label = output.target_id.and_then(|id| {
            observation
                .elements
                .iter()
                .find(|element| element.id == id)
                .map(|element| element.label.clone())
        });
        Self {
            command: observation.command.clone(),
            step: format!("{:?}", output.action),
            target_label,
            confidence_percent: (output.confidence.clamp(0.0, 1.0) * 100.0).round() as u8,
            risk: output.risk,
            decision: output.decision,
            stopped,
        }
    }

    pub fn render_text(&self) -> String {
        if self.stopped {
            return "FataDesk BERHENTI DARURAT".to_string();
        }
        format!(
            "FataDesk | {} | target: {} | keyakinan {}% | risiko {:?} | {:?}",
            self.step,
            self.target_label.as_deref().unwrap_or("-"),
            self.confidence_percent,
            self.risk,
            self.decision
        )
    }
}

/// Exact summary that must be shown before a dangerous action.
pub fn confirmation_text(observation: &Observation, output: &ModelOutput) -> String {
    let target = output
        .target_id
        .and_then(|id| observation.elements.iter().find(|e| e.id == id))
        .map(|e| e.label.as_str())
        .unwrap_or("-");
    format!(
        "FataDesk confirmation\nApp: {}\nWindow: {}\nAction: {:?}\nTarget: {}\nText: {}\nOriginal command: {}",
        observation.app,
        observation.window_title,
        output.action,
        target,
        output.text.as_deref().unwrap_or("-"),
        observation.command
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fatadesk_core::{mock_model, Element, Role};

    fn observation() -> Observation {
        Observation {
            command: "Klik Hapus".into(),
            command_locale: "id".into(),
            ui_locale: Some("id".into()),
            app: "Editor".into(),
            window_title: "Dokumen".into(),
            elements: vec![Element {
                id: 1,
                role: Role::Button,
                label: "Hapus".into(),
                value: None,
                enabled: true,
                selected: false,
                x: 0.9,
                y: 0.9,
            }],
            history: vec![],
        }
    }

    #[test]
    fn emergency_stop_and_overlay() {
        let stop = EmergencyStop::default();
        assert!(!stop.is_stopped());
        stop.stop();
        assert!(stop.is_stopped());
        let obs = observation();
        let out = mock_model(&obs);
        let overlay = OverlayState::from_decision(&obs, &out, stop.is_stopped());
        assert!(overlay.render_text().contains("BERHENTI DARURAT"));
        assert!(confirmation_text(&obs, &out).contains("Target: Hapus"));
    }

    #[test]
    fn local_history_roundtrip_and_clear() {
        let path = std::env::temp_dir().join("fatadesk-history-test.jsonl");
        let history = LocalHistory::new(&path);
        history.clear().unwrap();
        history
            .append(&HistoryEntry {
                timestamp_unix: 1,
                command: "Klik Simpan".into(),
                app: "Editor".into(),
                action: "Click".into(),
                target_label: Some("Simpan".into()),
                decision: "Execute".into(),
                result: "ok".into(),
            })
            .unwrap();
        assert_eq!(history.read_all().unwrap().len(), 1);
        history.clear().unwrap();
        assert!(history.read_all().unwrap().is_empty());
    }
}
