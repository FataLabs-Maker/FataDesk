//! ONNX runtime for the Fata-Action model.
//!
//! Mirrors the reference inference in `tools/infer_fata_action.py`:
//! serialization is exactly the training serialization from
//! `tools/train_fata_action.py::encode_example`
//! (`[CMD locale] command`, `[APP] app`, then one
//! `[id] role label [OFF]/[SEL]` segment per element, truncated to
//! 512 tokens), the five heads are action / decision / risk / element
//! pointer / text span, and decoding follows the same rules:
//!
//! - `target_id` is the pointer argmax, reported only when the
//!   decision is execute/confirm and the action is not wait/done. It
//!   is always one of the observed element ids; the model cannot
//!   invent an element.
//! - `text` is decoded only for `type_text`, with the span restricted
//!   to the command tokens and mapped back to an exact substring of
//!   the command.
//! - `key` is always `None`: no head predicts a key yet.
//! - `confidence` is the minimum softmax probability among the chosen
//!   action, decision, risk, and pointer. It is a weakest-head score,
//!   NOT a calibrated probability; calibration is still an open gate.
//!
//! The output is a plain [`ModelOutput`]; callers must still pass it
//! through `fatadesk_core::guard`, exactly like the mock model.

use fatadesk_core::{ActionKind, Decision, ModelOutput, Observation, Risk, Role};
use sentencepiece::SentencePieceProcessor;
use std::fmt;
use std::path::Path;

pub const MAX_LEN: usize = 512;

const ACTIONS: [ActionKind; 11] = [
    ActionKind::Click,
    ActionKind::DoubleClick,
    ActionKind::RightClick,
    ActionKind::TypeText,
    ActionKind::PressKey,
    ActionKind::Scroll,
    ActionKind::Select,
    ActionKind::OpenApp,
    ActionKind::FocusWindow,
    ActionKind::Wait,
    ActionKind::Done,
];
const DECISIONS: [Decision; 5] = [
    Decision::Execute,
    Decision::Ask,
    Decision::Confirm,
    Decision::Abstain,
    Decision::Done,
];
const RISKS: [Risk; 3] = [Risk::Safe, Risk::Confirm, Risk::Forbidden];

/// How an element's pointer score is pooled from per-token logits.
///
/// `Segment` (mean over the element's whole serialized segment) is how
/// iteration 3 is trained; `First` (segment's first token only) is how
/// iterations 1-2 were trained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointerMode {
    First,
    #[default]
    Segment,
}

impl PointerMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "first" => Some(Self::First),
            "segment" => Some(Self::Segment),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum ModelError {
    Tokenizer(String),
    Runtime(String),
    BadOutput(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Self::Runtime(e) => write!(f, "onnx runtime error: {e}"),
            Self::BadOutput(e) => write!(f, "unexpected model output: {e}"),
        }
    }
}

impl std::error::Error for ModelError {}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::Button => "button",
        Role::Link => "link",
        Role::TextField => "text_field",
        Role::PasswordField => "password_field",
        Role::Checkbox => "checkbox",
        Role::Radio => "radio",
        Role::MenuItem => "menu_item",
        Role::Tab => "tab",
        Role::ListItem => "list_item",
        Role::Window => "window",
        Role::Other => "other",
    }
}

/// One encoded observation plus the boundaries decoding needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Featurized {
    pub ids: Vec<i64>,
    pub element_ids: Vec<u32>,
    /// (start, end) token range per element, same order as element_ids.
    pub segments: Vec<(usize, usize)>,
    pub cmd_start: usize,
    pub cmd_end: usize,
    /// Byte offsets of each command token inside the command string.
    pub cmd_offsets: Vec<(usize, usize)>,
}

fn encode(sp: &SentencePieceProcessor, text: &str) -> Result<Vec<i64>, ModelError> {
    sp.encode(text)
        .map(|pieces| pieces.iter().map(|piece| piece.id as i64).collect())
        .map_err(|e| ModelError::Tokenizer(e.to_string()))
}

/// Serialize an observation exactly like training `encode_example`.
pub fn featurize(
    sp: &SentencePieceProcessor,
    observation: &Observation,
) -> Result<Featurized, ModelError> {
    let mut ids = encode(sp, &format!("[CMD {}] ", observation.command_locale))?;
    let cmd_start = ids.len();
    let command_pieces = sp
        .encode(&observation.command)
        .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
    let cmd_offsets: Vec<(usize, usize)> = command_pieces
        .iter()
        .map(|piece| (piece.span.0 as usize, piece.span.1 as usize))
        .collect();
    ids.extend(command_pieces.iter().map(|piece| piece.id as i64));
    ids.extend(encode(sp, &format!("\n[APP] {}", observation.app))?);

    let mut element_starts: Vec<(u32, usize)> = Vec::new();
    for element in &observation.elements {
        element_starts.push((element.id, ids.len()));
        let mut flags = String::new();
        if !element.enabled {
            flags.push_str(" [OFF]");
        }
        if element.selected {
            flags.push_str(" [SEL]");
        }
        ids.extend(encode(
            sp,
            &format!(
                "\n[{}] {} {}{}",
                element.id,
                role_name(element.role),
                element.label,
                flags
            ),
        )?);
    }
    ids.truncate(MAX_LEN);

    let cmd_end = (cmd_start + cmd_offsets.len()).min(ids.len());
    let ordered: Vec<(u32, usize)> = element_starts
        .into_iter()
        .filter(|(_, pos)| *pos < ids.len())
        .collect();
    let element_ids: Vec<u32> = ordered.iter().map(|(id, _)| *id).collect();
    let segments: Vec<(usize, usize)> = ordered
        .iter()
        .enumerate()
        .map(|(i, (_, pos))| {
            let end = ordered.get(i + 1).map(|(_, next)| *next).unwrap_or(ids.len());
            (*pos, end.max(pos + 1))
        })
        .collect();

    Ok(Featurized {
        ids,
        element_ids,
        segments,
        cmd_start,
        cmd_end,
        cmd_offsets,
    })
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|value| value / sum).collect()
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn pointer_scores(feat: &Featurized, pointer_logits: &[f32], mode: PointerMode) -> Vec<f32> {
    feat.segments
        .iter()
        .map(|(start, end)| match mode {
            PointerMode::First => pointer_logits[*start],
            PointerMode::Segment => {
                let slice = &pointer_logits[*start..*end];
                slice.iter().sum::<f32>() / slice.len() as f32
            }
        })
        .collect()
}

/// Decode one row of model outputs into the core contract.
///
/// `outputs` are the six head logit vectors in export order:
/// action, decision, risk, pointer, span_start, span_end.
pub fn decode(
    observation: &Observation,
    feat: &Featurized,
    outputs: &[Vec<f32>; 6],
    pointer_mode: PointerMode,
) -> Result<ModelOutput, ModelError> {
    let (action_logits, decision_logits, risk_logits) = (&outputs[0], &outputs[1], &outputs[2]);
    let (pointer_logits, span_start_logits, span_end_logits) =
        (&outputs[3], &outputs[4], &outputs[5]);
    if action_logits.len() != ACTIONS.len()
        || decision_logits.len() != DECISIONS.len()
        || risk_logits.len() != RISKS.len()
        || pointer_logits.len() < feat.ids.len()
        || span_start_logits.len() < feat.ids.len()
        || span_end_logits.len() < feat.ids.len()
    {
        return Err(ModelError::BadOutput(format!(
            "head sizes action={} decision={} risk={} pointer={} seq={}",
            action_logits.len(),
            decision_logits.len(),
            risk_logits.len(),
            pointer_logits.len(),
            feat.ids.len()
        )));
    }

    let action_probs = softmax(action_logits);
    let decision_probs = softmax(decision_logits);
    let risk_probs = softmax(risk_logits);
    let action = ACTIONS[argmax(&action_probs)];
    let decision = DECISIONS[argmax(&decision_probs)];
    let risk = RISKS[argmax(&risk_probs)];

    let scores = pointer_scores(feat, pointer_logits, pointer_mode);
    let pointer_probs = if scores.is_empty() {
        Vec::new()
    } else {
        softmax(&scores)
    };
    let target_id = if !scores.is_empty()
        && matches!(decision, Decision::Execute | Decision::Confirm)
        && !matches!(action, ActionKind::Wait | ActionKind::Done)
    {
        Some(feat.element_ids[argmax(&scores)])
    } else {
        None
    };

    let text = if action == ActionKind::TypeText && feat.cmd_end > feat.cmd_start {
        let start = feat.cmd_start + argmax(&span_start_logits[feat.cmd_start..feat.cmd_end]);
        let end = start + argmax(&span_end_logits[start..feat.cmd_end]);
        let char_begin = feat.cmd_offsets[start - feat.cmd_start].0;
        let char_end = feat.cmd_offsets[end - feat.cmd_start].1;
        observation
            .command
            .get(char_begin..char_end)
            .map(|slice| slice.trim().to_string())
    } else {
        None
    };

    let mut weakest = vec![
        action_probs[argmax(&action_probs)],
        decision_probs[argmax(&decision_probs)],
        risk_probs[argmax(&risk_probs)],
    ];
    if !pointer_probs.is_empty() {
        weakest.push(pointer_probs[argmax(&pointer_probs)]);
    }
    let confidence = weakest.iter().copied().fold(f32::INFINITY, f32::min);

    Ok(ModelOutput {
        action,
        target_id,
        text,
        key: None,
        risk,
        decision,
        confidence,
    })
}

/// A loaded Fata-Action ONNX model plus its SentencePiece tokenizer.
pub struct OnnxModel {
    // Environment must outlive the session.
    _environment: ort::environment::Environment,
    session: ort::session::Session,
    tokenizer: SentencePieceProcessor,
    pub pointer_mode: PointerMode,
}

impl OnnxModel {
    /// Load model + tokenizer.
    ///
    /// `dylib_path` points at the ONNX Runtime shared library
    /// (`libonnxruntime.so` / `onnxruntime.dll`); when `None`, the
    /// `ORT_DYLIB_PATH` environment variable is used, falling back to
    /// the platform library name on the loader search path.
    pub fn load(
        model_path: &Path,
        tokenizer_path: &Path,
        pointer_mode: PointerMode,
        dylib_path: Option<&Path>,
    ) -> Result<Self, ModelError> {
        let tokenizer = SentencePieceProcessor::open(tokenizer_path)
            .map_err(|e| ModelError::Tokenizer(e.to_string()))?;
        let builder = match dylib_path {
            Some(path) => ort::init_from(path),
            None => match std::env::var_os("ORT_DYLIB_PATH") {
                Some(path) => ort::init_from(path),
                None => Ok(ort::init()),
            },
        }
        .map_err(|e| ModelError::Runtime(e.to_string()))?;
        let environment = builder
            .with_name("fatadesk")
            .with_telemetry(false)
            .build()
            .map_err(|e| ModelError::Runtime(e.to_string()))?;
        let session = ort::session::Session::builder(&environment)
            .map_err(|e| ModelError::Runtime(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| ModelError::Runtime(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| ModelError::Runtime(e.to_string()))?;
        Ok(Self {
            _environment: environment,
            session,
            tokenizer,
            pointer_mode,
        })
    }

    pub fn predict(&mut self, observation: &Observation) -> Result<ModelOutput, ModelError> {
        let feat = featurize(&self.tokenizer, observation)?;
        let seq = feat.ids.len();
        let input_ids = ort::value::Tensor::<i64>::from_array(([1usize, seq], feat.ids.clone()))
            .map_err(|e| ModelError::Runtime(e.to_string()))?;
        let attention_mask =
            ort::value::Tensor::<i64>::from_array(([1usize, seq], vec![1i64; seq]))
                .map_err(|e| ModelError::Runtime(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![input_ids, attention_mask])
            .map_err(|e| ModelError::Runtime(e.to_string()))?;
        if outputs.len() != 6 {
            return Err(ModelError::BadOutput(format!(
                "expected 6 heads, got {}",
                outputs.len()
            )));
        }
        let mut heads: [Vec<f32>; 6] = Default::default();
        for (index, head) in heads.iter_mut().enumerate() {
            let (_, data) = outputs[index]
                .try_extract_tensor::<f32>()
                .map_err(|e| ModelError::Runtime(e.to_string()))?;
            *head = data.to_vec();
        }
        drop(outputs);
        decode(observation, &feat, &heads, self.pointer_mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fatadesk_core::{guard, Element};

    fn observation() -> Observation {
        Observation {
            command: "Klik Simpan".into(),
            command_locale: "id".into(),
            ui_locale: Some("id".into()),
            app: "FataDesk Demo".into(),
            window_title: "Dokumen contoh".into(),
            elements: vec![
                Element { id: 1, role: Role::Button, label: "Simpan".into(), value: None, enabled: true, selected: false, x: 0.82, y: 0.90 },
                Element { id: 2, role: Role::Button, label: "Batal".into(), value: None, enabled: true, selected: false, x: 0.68, y: 0.90 },
                Element { id: 3, role: Role::Button, label: "Hapus".into(), value: None, enabled: true, selected: false, x: 0.10, y: 0.90 },
                Element { id: 4, role: Role::TextField, label: "Judul".into(), value: None, enabled: true, selected: false, x: 0.50, y: 0.25 },
                Element { id: 5, role: Role::PasswordField, label: "Kata sandi".into(), value: None, enabled: true, selected: false, x: 0.50, y: 0.45 },
            ],
            history: vec![],
        }
    }

    fn feat(ids_len: usize) -> Featurized {
        Featurized {
            ids: vec![0; ids_len],
            element_ids: vec![1, 2, 3],
            segments: vec![(10, 14), (14, 18), (18, 22)],
            cmd_start: 8,
            cmd_end: 10,
            cmd_offsets: vec![(0, 4), (4, 11)],
        }
    }

    fn heads(pointer: Vec<f32>) -> [Vec<f32>; 6] {
        let mut action = vec![0.0; 11];
        action[0] = 10.0; // click
        let mut decision = vec![0.0; 5];
        decision[0] = 10.0; // execute
        let mut risk = vec![0.0; 3];
        risk[0] = 10.0; // safe
        [action, decision, risk, pointer, vec![0.0; 22], vec![0.0; 22]]
    }

    #[test]
    fn segment_pooling_differs_from_first_token() {
        let obs = observation();
        let mut pointer = vec![0.0; 22];
        pointer[10] = 3.0; // element 1 first token high, rest low
        pointer[14] = 1.0;
        pointer[15] = 1.0;
        pointer[16] = 1.0;
        pointer[17] = 1.0; // element 2 uniformly 1.0
        let first = decode(&obs, &feat(22), &heads(pointer.clone()), PointerMode::First).unwrap();
        let segment = decode(&obs, &feat(22), &heads(pointer), PointerMode::Segment).unwrap();
        assert_eq!(first.target_id, Some(1));
        assert_eq!(segment.target_id, Some(2));
        assert_eq!(guard(&obs, &segment, false, 0.10), Ok(Decision::Execute));
    }

    #[test]
    fn ask_decision_reports_no_target() {
        let obs = observation();
        let mut outputs = heads(vec![1.0; 22]);
        outputs[1] = vec![0.0, 10.0, 0.0, 0.0, 0.0]; // ask
        let out = decode(&obs, &feat(22), &outputs, PointerMode::Segment).unwrap();
        assert_eq!(out.decision, Decision::Ask);
        assert_eq!(out.target_id, None);
    }

    #[test]
    fn type_text_span_is_exact_command_substring() {
        let mut obs = observation();
        obs.command = "Ketik halo dunia".into();
        let mut outputs = heads(vec![1.0; 22]);
        outputs[0] = vec![0.0; 11];
        outputs[0][3] = 10.0; // type_text
        outputs[4][9] = 10.0; // span start = second command token
        outputs[5][9] = 10.0; // span end = same token
        let mut f = feat(22);
        f.cmd_offsets = vec![(0, 5), (5, 10)];
        let out = decode(&obs, &f, &outputs, PointerMode::Segment).unwrap();
        assert_eq!(out.text.as_deref(), Some("halo"));
    }
}
