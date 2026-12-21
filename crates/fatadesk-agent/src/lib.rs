//! FataDesk agent loop.
//!
//! One step is: observe the real window through a platform adapter, ask
//! the chosen brain (local Fata-Action, a user-chosen external model, or
//! the mock model in tests) for one constrained decision, run the
//! deterministic safety guard outside the model, ask the user to confirm
//! when the guard or the decision requires it, execute through the same
//! adapter, then observe again.
//!
//! Nothing in this crate executes on its own: callers opt in explicitly
//! (the CLI requires `--execute`), the emergency stop is checked before
//! execution, and any invalid or unsafe decision ends in abstain/blocked
//! with no adapter action.

use fatadesk_core::{guard, ActionKind, Decision, Element, GuardError, ModelOutput, Observation};
use fatadesk_ui::{confirmation_text, EmergencyStop, HistoryEntry, HudPhase, HudState, LocalHistory};
use std::fmt::Display;
use std::time::{SystemTime, UNIX_EPOCH};

/// A platform desktop adapter that can observe a real window and execute
/// a click or typing on an element from that same observation.
pub trait DesktopAdapter {
    type Error: Display;

    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, Self::Error>;
    fn execute_click(&self, element: &Element) -> Result<(), Self::Error>;
    fn execute_type(&self, element: &Element, text: &str) -> Result<(), Self::Error>;
}

/// What one agent step did, for display and history.
#[derive(Debug, Clone)]
pub struct StepReport {
    pub observation: Option<Observation>,
    pub output: Option<ModelOutput>,
    /// Observation taken again after a successful execution.
    pub after: Option<Observation>,
    pub executed: bool,
    pub decision: Option<Decision>,
    pub reason: String,
}

impl StepReport {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            observation: None,
            output: None,
            after: None,
            executed: false,
            decision: None,
            reason: reason.into(),
        }
    }
}

fn record(history: Option<&LocalHistory>, report: &StepReport) {
    let (Some(history), Some(observation)) = (history, &report.observation) else {
        return;
    };
    let target_label = report.output.as_ref().and_then(|output| {
        output.target_id.and_then(|id| {
            observation
                .elements
                .iter()
                .find(|element| element.id == id)
                .map(|element| element.label.clone())
        })
    });
    let entry = HistoryEntry {
        timestamp_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        command: observation.command.clone(),
        app: observation.app.clone(),
        action: report
            .output
            .as_ref()
            .map(|output| format!("{:?}", output.action))
            .unwrap_or_else(|| "None".to_string()),
        target_label,
        decision: report
            .decision
            .map(|decision| format!("{decision:?}"))
            .unwrap_or_else(|| "None".to_string()),
        result: if report.executed {
            "executed".to_string()
        } else {
            report.reason.clone()
        },
    };
    // History is best-effort local bookkeeping; a write failure must not
    // change the safety outcome of the step.
    let _ = history.append(&entry);
}

/// Run one observe -> brain -> guard -> confirm -> execute -> re-observe
/// step. `brain` returns the chosen model's decision; `confirmer` shows
/// the exact confirmation text and returns true only on explicit user
/// approval.
pub fn run_step<A: DesktopAdapter>(
    adapter: &A,
    command: &str,
    command_locale: &str,
    brain: &mut dyn FnMut(&Observation) -> Result<ModelOutput, String>,
    confirmer: &mut dyn FnMut(&str) -> bool,
    emergency: &EmergencyStop,
    history: Option<&LocalHistory>,
) -> StepReport {
    run_step_with_history(adapter, command, command_locale, &[], brain, confirmer, emergency, history)
}

/// Like `run_step`, but the observation carries summaries of earlier task
/// steps so a planner brain can decide the next action. The local
/// Fata-Action model ignores history; it stays one action per step.
#[allow(clippy::too_many_arguments)]
pub fn run_step_with_history<A: DesktopAdapter>(
    adapter: &A,
    command: &str,
    command_locale: &str,
    step_history: &[String],
    brain: &mut dyn FnMut(&Observation) -> Result<ModelOutput, String>,
    confirmer: &mut dyn FnMut(&str) -> bool,
    emergency: &EmergencyStop,
    history: Option<&LocalHistory>,
) -> StepReport {
    let mut report = StepReport::new("not executed");
    if emergency.is_stopped() {
        report.reason = "emergency stop is active; nothing executed".to_string();
        return report;
    }

    let observation = match adapter.observe(command, command_locale) {
        Ok(observation) => observation,
        Err(error) => {
            report.reason = format!("observation failed: {error}");
            return report;
        }
    };
    let mut observation = observation;
    observation.history = step_history.to_vec();
    report.observation = Some(observation.clone());

    let output = match brain(&observation) {
        Ok(output) => output,
        Err(error) => {
            // An invalid or failed brain output abstains; it never executes.
            report.decision = Some(Decision::Abstain);
            report.reason = format!("brain failed, abstaining: {error}");
            record(history, &report);
            return report;
        }
    };
    report.output = Some(output.clone());
    report.decision = Some(output.decision);

    match output.decision {
        Decision::Ask | Decision::Abstain | Decision::Done => {
            report.reason = format!("decision {:?}; nothing executed", output.decision);
            record(history, &report);
            return report;
        }
        Decision::Execute | Decision::Confirm => {}
    }

    // A Confirm decision, or a guard ConfirmationRequired on an Execute
    // decision, both need explicit user approval of the exact text.
    let mut confirmed = false;
    if output.decision == Decision::Confirm {
        if !confirmer(&confirmation_text(&observation, &output)) {
            report.reason = "user did not confirm; nothing executed".to_string();
            record(history, &report);
            return report;
        }
        confirmed = true;
    }
    // The guard sees the decision as Execute once the user confirmed a
    // Confirm decision; every other check still applies in full.
    let mut candidate = output.clone();
    candidate.decision = Decision::Execute;
    match guard(&observation, &candidate, confirmed, 0.70) {
        Ok(Decision::Execute) => {}
        Err(GuardError::ConfirmationRequired) => {
            if !confirmer(&confirmation_text(&observation, &output)) {
                report.reason = "confirmation required and not approved; nothing executed"
                    .to_string();
                record(history, &report);
                return report;
            }
            if let Err(error) = guard(&observation, &candidate, true, 0.70) {
                report.reason = format!("guard blocked after confirmation: {error}");
                record(history, &report);
                return report;
            }
        }
        Ok(other) => {
            report.decision = Some(other);
            report.reason = format!("guard returned {other:?}; nothing executed");
            record(history, &report);
            return report;
        }
        Err(error) => {
            report.reason = format!("guard blocked: {error}");
            record(history, &report);
            return report;
        }
    }

    // Only click/select/type on an element from this observation can run.
    let Some(target_id) = output.target_id else {
        report.reason = "no target element; nothing executed".to_string();
        record(history, &report);
        return report;
    };
    let Some(element) = observation
        .elements
        .iter()
        .find(|element| element.id == target_id)
    else {
        report.reason = format!("target {target_id} was not observed; nothing executed");
        record(history, &report);
        return report;
    };

    if emergency.is_stopped() {
        report.reason = "emergency stop is active; nothing executed".to_string();
        record(history, &report);
        return report;
    }

    let result = match output.action {
        ActionKind::Click | ActionKind::Select => adapter.execute_click(element),
        ActionKind::TypeText => match output.text.as_deref() {
            Some(text) if !text.is_empty() => adapter.execute_type(element, text),
            _ => {
                report.reason = "type action without text; nothing executed".to_string();
                record(history, &report);
                return report;
            }
        },
        other => {
            report.reason = format!("action {other:?} is not executable yet; nothing executed");
            record(history, &report);
            return report;
        }
    };
    match result {
        Ok(()) => {
            report.executed = true;
            report.decision = Some(Decision::Execute);
            report.reason = "executed".to_string();
            report.after = adapter.observe(command, command_locale).ok();
        }
        Err(error) => {
            report.reason = format!("adapter execution failed: {error}");
        }
    }
    record(history, &report);
    report
}


/// Outcome of a bounded multi-step task.
#[derive(Debug, Clone)]
pub struct TaskReport {
    pub steps: Vec<StepReport>,
    pub completed: bool,
    pub reason: String,
}

/// Run a bounded multi-step task: observe -> decide -> guard -> confirm
/// -> execute -> re-observe, repeated at most `max_steps` times.
///
/// Two honest modes share this loop:
/// - Planner mode (`explicit_steps` is `None`): the brain sees the goal
///   plus summaries of earlier steps and decides each next action. This
///   is meant for a user-chosen external model; the local Fata-Action
///   model cannot plan like an LLM and is not claimed to.
/// - Explicit-steps mode: the user supplied the step commands; the brain
///   (local Fata-Action by default) decides one action per step.
///
/// The loop stops when the brain reports Done, asks, or abstains, when a
/// confirmation is rejected, when the guard blocks, when the emergency
/// stop / physical takeover trips, or when the step budget runs out.
/// Every step passes the same guard and dangerous-action confirmation as
/// a single step; a planner can never approve its own action.
#[allow(clippy::too_many_arguments)]
pub fn run_task<A: DesktopAdapter>(
    adapter: &A,
    goal: &str,
    command_locale: &str,
    max_steps: u32,
    explicit_steps: Option<&[String]>,
    brain: &mut dyn FnMut(&Observation) -> Result<ModelOutput, String>,
    confirmer: &mut dyn FnMut(&str) -> bool,
    emergency: &EmergencyStop,
    history: Option<&LocalHistory>,
    status: &mut dyn FnMut(&HudState),
) -> TaskReport {
    let budget = match explicit_steps {
        Some(steps) => (steps.len() as u32).min(max_steps.max(1)),
        None => max_steps.max(1),
    };
    let mut report = TaskReport { steps: Vec::new(), completed: false, reason: String::new() };
    let mut summaries: Vec<String> = Vec::new();
    for index in 0..budget {
        if emergency.is_stopped() {
            report.reason = "stopped by user takeover or emergency stop".to_string();
            let mut hud = HudState::new(HudPhase::Stopped, report.reason.clone());
            hud.step = index;
            hud.max_steps = budget;
            status(&hud);
            return report;
        }
        let command = match explicit_steps {
            Some(steps) => steps[index as usize].clone(),
            None => goal.to_string(),
        };
        let mut hud = HudState::new(
            if explicit_steps.is_some() { HudPhase::Step } else { HudPhase::Planning },
            command.clone(),
        );
        hud.step = index + 1;
        hud.max_steps = budget;
        status(&hud);
        let step = run_step_with_history(
            adapter, &command, command_locale, &summaries, brain, confirmer, emergency, history,
        );
        let decision = step.decision;
        let executed = step.executed;
        let reason = step.reason.clone();
        let action = step.output.as_ref().map(|o| format!("{:?}", o.action)).unwrap_or_else(|| "None".into());
        let target = step.output.as_ref().and_then(|o| o.target_id).map(|id| id.to_string()).unwrap_or_else(|| "-".into());
        summaries.push(format!("step {}: {command} -> {action} target {target}: {reason}", index + 1));
        report.steps.push(step);
        match decision {
            Some(Decision::Done) => {
                report.completed = true;
                report.reason = "brain reported the task done".to_string();
                break;
            }
            Some(Decision::Ask) => {
                report.reason = "brain asked for clarification; task paused".to_string();
                break;
            }
            Some(Decision::Abstain) => {
                report.reason = "brain abstained; task stopped".to_string();
                break;
            }
            _ if executed => {
                if explicit_steps.is_some() && index + 1 == budget {
                    report.completed = true;
                    report.reason = "all explicit steps executed".to_string();
                }
                continue;
            }
            _ => {
                report.reason = format!("step did not execute: {reason}");
                break;
            }
        }
    }
    if report.reason.is_empty() {
        report.reason = format!("step budget of {budget} reached without a done decision");
    }
    let mut hud = HudState::new(
        if report.completed { HudPhase::Done } else { HudPhase::Stopped },
        report.reason.clone(),
    );
    hud.step = report.steps.len() as u32;
    hud.max_steps = budget;
    status(&hud);
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use fatadesk_core::{Risk, Role};
    use std::cell::RefCell;

    #[derive(Default)]
    struct FakeAdapter {
        clicks: RefCell<Vec<u32>>,
        types: RefCell<Vec<(u32, String)>>,
    }

    impl DesktopAdapter for FakeAdapter {
        type Error = String;

        fn observe(
            &self,
            command: &str,
            command_locale: &str,
        ) -> Result<Observation, Self::Error> {
            Ok(Observation {
                command: command.to_string(),
                command_locale: command_locale.to_string(),
                ui_locale: Some("id".to_string()),
                app: "Editor".to_string(),
                window_title: "Document".to_string(),
                elements: vec![
                    Element {
                        id: 1,
                        role: Role::Button,
                        label: "Simpan".to_string(),
                        value: None,
                        enabled: true,
                        selected: false,
                        x: 0.8,
                        y: 0.9,
                    },
                    Element {
                        id: 2,
                        role: Role::Button,
                        label: "Hapus".to_string(),
                        value: None,
                        enabled: true,
                        selected: false,
                        x: 0.1,
                        y: 0.9,
                    },
                    Element {
                        id: 3,
                        role: Role::PasswordField,
                        label: "Kata Sandi".to_string(),
                        value: None,
                        enabled: true,
                        selected: false,
                        x: 0.5,
                        y: 0.5,
                    },
                ],
                history: vec![],
            })
        }

        fn execute_click(&self, element: &Element) -> Result<(), Self::Error> {
            self.clicks.borrow_mut().push(element.id);
            Ok(())
        }

        fn execute_type(&self, element: &Element, text: &str) -> Result<(), Self::Error> {
            self.types.borrow_mut().push((element.id, text.to_string()));
            Ok(())
        }
    }

    fn output(target_id: u32, decision: Decision) -> ModelOutput {
        ModelOutput {
            action: ActionKind::Click,
            target_id: Some(target_id),
            text: None,
            key: None,
            risk: Risk::Safe,
            decision,
            confidence: 0.99,
        }
    }

    fn run(
        adapter: &FakeAdapter,
        brain_output: ModelOutput,
        approve: bool,
    ) -> StepReport {
        let emergency = EmergencyStop::default();
        run_step(
            adapter,
            "Klik Simpan",
            "id",
            &mut |_| Ok(brain_output.clone()),
            &mut |_| approve,
            &emergency,
            None,
        )
    }

    #[test]
    fn safe_click_executes_and_reobserves() {
        let adapter = FakeAdapter::default();
        let report = run(&adapter, output(1, Decision::Execute), false);
        assert!(report.executed);
        assert_eq!(*adapter.clicks.borrow(), vec![1]);
        assert!(report.after.is_some());
    }

    #[test]
    fn dangerous_click_without_confirmation_never_executes() {
        let adapter = FakeAdapter::default();
        // The brain claims the delete button is safe; the guard disagrees.
        let report = run(&adapter, output(2, Decision::Execute), false);
        assert!(!report.executed);
        assert!(adapter.clicks.borrow().is_empty());
    }

    #[test]
    fn dangerous_click_with_confirmation_executes() {
        let adapter = FakeAdapter::default();
        let report = run(&adapter, output(2, Decision::Confirm), true);
        assert!(report.executed);
        assert_eq!(*adapter.clicks.borrow(), vec![2]);
    }

    #[test]
    fn abstain_and_invented_target_never_execute() {
        let adapter = FakeAdapter::default();
        let report = run(&adapter, output(1, Decision::Abstain), true);
        assert!(!report.executed);
        let report = run(&adapter, output(999, Decision::Execute), true);
        assert!(!report.executed);
        assert!(adapter.clicks.borrow().is_empty());
    }

    #[test]
    fn password_target_and_emergency_stop_never_execute() {
        let adapter = FakeAdapter::default();
        let mut type_password = output(3, Decision::Execute);
        type_password.action = ActionKind::TypeText;
        type_password.text = Some("Simpan".to_string());
        let report = run(&adapter, type_password, true);
        assert!(!report.executed);
        assert!(adapter.types.borrow().is_empty());

        let emergency = EmergencyStop::default();
        emergency.stop();
        let report = run_step(
            &adapter,
            "Klik Simpan",
            "id",
            &mut |_| Ok(output(1, Decision::Execute)),
            &mut |_| true,
            &emergency,
            None,
        );
        assert!(!report.executed);
        assert!(adapter.clicks.borrow().is_empty());
    }

    #[test]
    fn multi_step_planner_runs_until_done_and_respects_budget() {
        let adapter = FakeAdapter::default();
        let emergency = EmergencyStop::default();
        let mut calls = 0;
        let report = run_task(
            &adapter, "Simpan dua kali", "id", 5, None,
            &mut |obs| {
                calls += 1;
                // Planner sees earlier step summaries.
                if calls == 2 { assert_eq!(obs.history.len(), 1); }
                Ok(if calls < 3 { output(1, Decision::Execute) } else {
                    ModelOutput { action: ActionKind::Done, target_id: None, text: None, key: None,
                        risk: Risk::Safe, decision: Decision::Done, confidence: 0.99 }
                })
            },
            &mut |_| false, &emergency, None, &mut |_| {},
        );
        assert!(report.completed, "{}", report.reason);
        assert_eq!(*adapter.clicks.borrow(), vec![1, 1]);

        // Budget: a brain that never finishes is cut off.
        let adapter = FakeAdapter::default();
        let report = run_task(
            &adapter, "loop", "id", 2, None,
            &mut |_| Ok(output(1, Decision::Execute)),
            &mut |_| false, &emergency, None, &mut |_| {},
        );
        assert!(!report.completed);
        assert_eq!(report.steps.len(), 2);
    }

    #[test]
    fn explicit_steps_and_takeover_stop() {
        let adapter = FakeAdapter::default();
        let emergency = EmergencyStop::default();
        let steps = vec!["Klik Simpan".to_string(), "Klik Simpan".to_string()];
        let report = run_task(
            &adapter, "goal", "id", 5, Some(&steps),
            &mut |_| Ok(output(1, Decision::Execute)),
            &mut |_| false, &emergency, None, &mut |_| {},
        );
        assert!(report.completed, "{}", report.reason);
        assert_eq!(adapter.clicks.borrow().len(), 2);

        // Takeover (emergency stop tripped between steps) halts the task.
        let adapter = FakeAdapter::default();
        let emergency = EmergencyStop::default();
        let trip = emergency.clone();
        let report = run_task(
            &adapter, "goal", "id", 5, None,
            &mut |_| { trip.stop(); Ok(output(1, Decision::Execute)) },
            &mut |_| false, &emergency, None, &mut |_| {},
        );
        assert!(!report.completed);
        assert!(adapter.clicks.borrow().is_empty(), "takeover must block execution");
    }
}
