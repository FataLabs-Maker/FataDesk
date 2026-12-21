//! Overlay state, confirmation, local history, and emergency stop.
//!
//! The Linux graphical overlay is `tools/fatadesk_overlay.py` (GTK 3) and
//! the Windows one is a native Win32 window (`windows_overlay`), both
//! driven through `overlay_confirm`; the safety logic and displayed text
//! live here so the graphical UI cannot change the rules. The Windows
//! renderer is cross-compile checked only, not yet run on a real PC.

use fatadesk_core::{Decision, ModelOutput, Observation, Risk};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[cfg(windows)]
mod windows_overlay;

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
            return "FataDesk EMERGENCY STOP".to_string();
        }
        format!(
            "FataDesk | {} | target: {} | confidence {}% | risk {:?} | {:?}",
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

/// Ask the human on the server's own terminal (`/dev/tty` on Linux,
/// `CONIN$`/`CONOUT$` on Windows), never on stdin/stdout. This matters for
/// the MCP server: its stdin/stdout are the protocol pipe, so the calling
/// agent cannot approve its own dangerous action. No terminal = reject.
pub fn terminal_confirm(text: &str) -> bool {
    #[cfg(target_os = "linux")]
    let (reader, writer) = ("/dev/tty", "/dev/tty");
    #[cfg(windows)]
    let (reader, writer) = ("CONIN$", "CONOUT$");
    #[cfg(not(any(target_os = "linux", windows)))]
    let (reader, writer) = ("", "");
    let Ok(mut out) = OpenOptions::new().write(true).open(writer) else {
        return false;
    };
    if writeln!(out, "{text}\nType yes to execute this action:").is_err() {
        return false;
    }
    let _ = out.flush();
    let Ok(file) = fs::File::open(reader) else {
        return false;
    };
    let mut line = String::new();
    if io::BufRead::read_line(&mut io::BufReader::new(file), &mut line).is_err() {
        return false;
    }
    line.trim().eq_ignore_ascii_case("yes")
}

/// Result of asking in the graphical overlay. `Unavailable` means the
/// overlay itself could not be shown, so the caller may fall back to
/// terminal confirmation; an explicit Reject never falls back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayOutcome {
    Approved,
    Rejected,
    Unavailable,
}

/// Ask the human in the native graphical overlay (Linux GTK window in
/// `tools/fatadesk_overlay.py`, path overridable with
/// `FATADESK_OVERLAY_SCRIPT`, interpreter with `FATADESK_PYTHON`;
/// native Win32 window on Windows). Approve = true; Reject, timeout,
/// window close, or Emergency stop = false (emergency also trips
/// `emergency`).
pub fn overlay_confirm(
    text: &str,
    history_path: Option<&Path>,
    emergency: &EmergencyStop,
) -> bool {
    overlay_confirm_outcome(text, history_path, emergency) == OverlayOutcome::Approved
}

/// Like `overlay_confirm`, but distinguishes "overlay could not be
/// shown" (`Unavailable`, terminal fallback allowed) from an explicit
/// human Reject (never falls back).
pub fn overlay_confirm_outcome(
    text: &str,
    history_path: Option<&Path>,
    emergency: &EmergencyStop,
) -> OverlayOutcome {
    #[cfg(target_os = "linux")]
    {
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};
        let script = std::env::var_os("FATADESK_OVERLAY_SCRIPT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("tools/fatadesk_overlay.py"));
        if !script.exists() {
            return OverlayOutcome::Unavailable;
        }
        let python = std::env::var_os("FATADESK_PYTHON")
            .unwrap_or_else(|| std::ffi::OsString::from("python3"));
        let mut command = Command::new(python);
        command
            .arg(&script)
            .arg("--confirm-text")
            .arg(text)
            .arg("--timeout")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        if let Some(path) = history_path {
            command.arg("--history").arg(path);
        }
        let Ok(mut child) = command.spawn() else {
            return OverlayOutcome::Unavailable;
        };
        let deadline = Instant::now() + Duration::from_secs(70);
        loop {
            match child.try_wait() {
                Ok(Some(status)) => match status.code() {
                    Some(0) => return OverlayOutcome::Approved,
                    Some(2) => {
                        emergency.stop();
                        return OverlayOutcome::Rejected;
                    }
                    _ => return OverlayOutcome::Rejected,
                },
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        return OverlayOutcome::Rejected;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(_) => return OverlayOutcome::Rejected,
            }
        }
    }
    #[cfg(windows)]
    {
        windows_overlay::windows_overlay_confirm(text, history_path, emergency)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (text, history_path, emergency);
        OverlayOutcome::Unavailable
    }
}


/// Live HUD status shown while a task runs. Written to a small JSON file
/// the graphical HUD polls; the terminal prints the same text. The HUD is
/// display-only: it cannot approve, execute, or override the guard. Its
/// Stop button writes the emergency-stop file instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudPhase {
    Listening,
    Transcribing,
    Planning,
    Step,
    WaitingConfirmation,
    VisionActive,
    Stopped,
    Done,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HudState {
    pub phase: HudPhase,
    pub step: u32,
    pub max_steps: u32,
    pub detail: String,
    /// True only while a screenshot is being sent to an external vision
    /// model the user explicitly enabled for this session.
    pub vision_active: bool,
    pub transcript: Option<String>,
}

impl HudState {
    pub fn new(phase: HudPhase, detail: impl Into<String>) -> Self {
        Self { phase, step: 0, max_steps: 0, detail: detail.into(), vision_active: false, transcript: None }
    }
    pub fn render_text(&self) -> String {
        let phase = match self.phase {
            HudPhase::Listening => "Listening (push-to-talk)",
            HudPhase::Transcribing => "Transcribing voice command",
            HudPhase::Planning => "Planning",
            HudPhase::Step => "Working",
            HudPhase::WaitingConfirmation => "Waiting for your confirmation",
            HudPhase::VisionActive => "Screen vision ACTIVE (external model)",
            HudPhase::Stopped => "Stopped",
            HudPhase::Done => "Done",
        };
        let mut text = format!("FataDesk HUD | {phase}");
        if self.max_steps > 0 {
            text.push_str(&format!(" | step {}/{}", self.step, self.max_steps));
        }
        if self.vision_active {
            text.push_str(" | VISION ON");
        }
        if !self.detail.is_empty() {
            text.push_str(&format!(" | {}", self.detail));
        }
        if let Some(transcript) = &self.transcript {
            text.push_str(&format!(" | heard: \"{transcript}\""));
        }
        text.push_str(" | move mouse / press a key / Stop to take over");
        text
    }
    /// Atomically replace the HUD status file the graphical HUD polls.
    pub fn write_to(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_string(self).map_err(io::Error::other)?)?;
        fs::rename(&tmp, path)
    }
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
        assert!(overlay.render_text().contains("EMERGENCY STOP"));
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

    #[test]
    fn hud_state_renders_and_roundtrips() {
        let mut hud = HudState::new(HudPhase::Step, "Klik Simpan");
        hud.step = 2;
        hud.max_steps = 5;
        hud.vision_active = true;
        hud.transcript = Some("klik simpan".into());
        let text = hud.render_text();
        assert!(text.contains("step 2/5"));
        assert!(text.contains("VISION ON"));
        assert!(text.contains("heard:"));
        let path = std::env::temp_dir().join("fatadesk-hud-test.json");
        hud.write_to(&path).unwrap();
        let back: HudState = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back.step, 2);
        assert!(back.vision_active);
    }
}
