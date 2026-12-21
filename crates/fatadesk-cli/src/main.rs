use fatadesk_agent::{run_step, run_task, StepReport, TaskReport};
use fatadesk_core::{guard, mock_model, Decision, Element, ModelOutput, Observation, Role};
use fatadesk_external::{predict_or_abstain_with, ExternalConfig};
use fatadesk_media::{capture_screen, record_push_to_talk, transcribe, SttEngine, TakeoverWatcher};
use fatadesk_model::{OnnxModel, PointerMode};
use fatadesk_ui::{
    overlay_confirm_outcome, EmergencyStop, HudPhase, HudState, LocalHistory, OverlayOutcome,
};
use std::env;
use std::fs;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

fn element(id: u32, role: Role, label: &str, x: f32, y: f32) -> Element {
    Element {
        id,
        role,
        label: label.to_string(),
        value: None,
        enabled: true,
        selected: false,
        x,
        y,
    }
}

fn demo(command: String) -> Observation {
    Observation {
        command,
        command_locale: "id".to_string(),
        ui_locale: Some("id".to_string()),
        app: "FataDesk Demo".to_string(),
        window_title: "Dokumen contoh".to_string(),
        elements: vec![
            element(1, Role::Button, "Simpan", 0.82, 0.90),
            element(2, Role::Button, "Batal", 0.68, 0.90),
            element(3, Role::Button, "Hapus", 0.10, 0.90),
            element(4, Role::TextField, "Judul", 0.50, 0.25),
            element(5, Role::PasswordField, "Kata sandi", 0.50, 0.45),
        ],
        history: vec![],
    }
}

struct Options {
    confirmed: bool,
    execute: bool,
    overlay: bool,
    locale: String,
    bench: bool,
    observation_path: Option<PathBuf>,
    model_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    pointer_mode: PointerMode,
    ort_dylib: Option<PathBuf>,
    external: bool,
    external_base_url: Option<String>,
    external_model: Option<String>,
    brain: Option<String>,
    voice: bool,
    voice_wav: Option<PathBuf>,
    voice_seconds: u32,
    stt_cmd: Option<String>,
    stt_external: bool,
    stt_base_url: Option<String>,
    stt_model: Option<String>,
    task: bool,
    max_steps: u32,
    steps: Option<Vec<String>>,
    vision_external: bool,
    hud: bool,
    screenshot_out: Option<PathBuf>,
    no_takeover: bool,
    command_words: Vec<String>,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        confirmed: false,
        execute: false,
        overlay: false,
        locale: "id".to_string(),
        bench: false,
        observation_path: None,
        model_path: env::var_os("FATADESK_MODEL").map(PathBuf::from),
        tokenizer_path: env::var_os("FATADESK_TOKENIZER").map(PathBuf::from),
        pointer_mode: match env::var("FATADESK_POINTER_MODE") {
            Ok(value) => PointerMode::parse(&value)
                .ok_or_else(|| format!("invalid FATADESK_POINTER_MODE: {value}"))?,
            Err(_) => PointerMode::default(),
        },
        ort_dylib: env::var_os("ORT_DYLIB_PATH").map(PathBuf::from),
        // External mode is opt-in only: setting the FATADESK_EXTERNAL_*
        // environment variables alone never enables it.
        external: false,
        external_base_url: None,
        external_model: None,
        brain: None,
        voice: false,
        voice_wav: None,
        voice_seconds: 5,
        stt_cmd: env::var("FATADESK_STT_CMD").ok(),
        stt_external: false,
        stt_base_url: env::var("FATADESK_STT_BASE_URL").ok(),
        stt_model: env::var("FATADESK_STT_MODEL").ok(),
        task: false,
        max_steps: 10,
        steps: None,
        vision_external: false,
        hud: false,
        screenshot_out: None,
        no_takeover: false,
        command_words: Vec::new(),
    };
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let mut value = |name: &str| {
            iter.next()
                .map(PathBuf::from)
                .ok_or_else(|| format!("{name} requires a path"))
        };
        match arg.as_str() {
            "--confirmed" => options.confirmed = true,
            // Real execution is opt-in only; without this flag the CLI
            // never clicks or types on a real window.
            "--execute" => options.execute = true,
            // Graphical overlay confirmation instead of the terminal.
            "--overlay" => options.overlay = true,
            "--locale" => {
                options.locale = iter.next().cloned().ok_or("--locale requires a locale")?
            }
            "--external" => options.external = true,
            "--external-base-url" => {
                options.external_base_url = Some(
                    iter.next()
                        .cloned()
                        .ok_or("--external-base-url requires a URL")?,
                )
            }
            "--external-model" => {
                options.external_model = Some(
                    iter.next()
                        .cloned()
                        .ok_or("--external-model requires a model name")?,
                )
            }
            "--brain" => {
                options.brain = Some(iter.next().cloned().ok_or(
                    "--brain requires local|external|vision-external|mock",
                )?)
            }
            // Push-to-talk voice command (microphone only while recording).
            "--voice" => options.voice = true,
            "--voice-wav" => options.voice_wav = Some(value("--voice-wav")?),
            "--voice-seconds" => {
                options.voice_seconds = iter
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--voice-seconds requires a number")?
            }
            "--stt-cmd" => {
                options.stt_cmd = Some(iter.next().cloned().ok_or("--stt-cmd requires a command")?)
            }
            // External speech-to-text is a separate explicit opt-in.
            "--stt-external" => options.stt_external = true,
            "--stt-base-url" => {
                options.stt_base_url =
                    Some(iter.next().cloned().ok_or("--stt-base-url requires a URL")?)
            }
            "--stt-model" => {
                options.stt_model =
                    Some(iter.next().cloned().ok_or("--stt-model requires a model name")?)
            }
            // Bounded multi-step task (planner brain or explicit steps).
            "--task" => options.task = true,
            "--max-steps" => {
                options.max_steps = iter
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or("--max-steps requires a number")?
            }
            "--steps" => {
                let raw = iter.next().cloned().ok_or("--steps requires 'step; step; ...'")?;
                options.steps = Some(
                    raw.split(';').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect(),
                );
                options.task = true;
            }
            // Screen vision to the external model: explicit per session.
            "--vision-external" => options.vision_external = true,
            "--hud" => options.hud = true,
            "--screenshot-out" => options.screenshot_out = Some(value("--screenshot-out")?),
            "--no-takeover" => options.no_takeover = true,
            "--bench" => options.bench = true,
            "--observation" => options.observation_path = Some(value("--observation")?),
            "--model" => options.model_path = Some(value("--model")?),
            "--tokenizer" => options.tokenizer_path = Some(value("--tokenizer")?),
            "--ort-dylib" => options.ort_dylib = Some(value("--ort-dylib")?),
            "--pointer-mode" => {
                let raw = iter
                    .next()
                    .ok_or("--pointer-mode requires first|segment")?;
                options.pointer_mode = PointerMode::parse(raw)
                    .ok_or_else(|| format!("invalid --pointer-mode: {raw}"))?;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown flag: {other}"));
            }
            word => options.command_words.push(word.to_string()),
        }
    }
    Ok(options)
}


fn hud_file_path() -> PathBuf {
    env::var_os("FATADESK_HUD_FILE").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("fatadesk-hud.json"))
}
fn stop_file_path() -> PathBuf {
    env::var_os("FATADESK_EMERGENCY_STOP_FILE").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("fatadesk-emergency-stop"))
}
fn show_hud(state: &HudState) {
    println!("{}", state.render_text());
    let _ = state.write_to(&hud_file_path());
}
/// Spawn the graphical HUD (Linux GTK). Returns the child so the caller
/// can close it when the task ends. On Windows the confirmation overlay
/// is native and status is printed; a persistent Win32 HUD window is not
/// built yet, which the README states honestly.
fn spawn_hud() -> Option<std::process::Child> {
    #[cfg(target_os = "linux")]
    {
        let script = env::var_os("FATADESK_OVERLAY_SCRIPT").map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("tools/fatadesk_overlay.py"));
        if !script.exists() { return None; }
        let python = env::var_os("FATADESK_PYTHON").unwrap_or_else(|| std::ffi::OsString::from("python3"));
        std::process::Command::new(python)
            .arg(&script)
            .arg("--hud-file").arg(hud_file_path())
            .arg("--stop-file").arg(stop_file_path())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .spawn().ok()
    }
    #[cfg(not(target_os = "linux"))]
    { None }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut options = match parse_args(&args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
    // Hybrid brain selection: one explicit choice, no silent fallback.
    // Local Fata-Action is the default; external and vision-external run
    // only when selected here or with their dedicated flags.
    match options.brain.as_deref() {
        None | Some("local") => {}
        Some("external") => options.external = true,
        Some("vision-external") => { options.external = true; options.vision_external = true; }
        Some("mock") => { options.model_path = None; }
        Some(other) => {
            eprintln!("unknown --brain {other}; use local|external|vision-external|mock");
            return ExitCode::FAILURE;
        }
    }
    if options.vision_external && !options.external {
        eprintln!("--vision-external requires --external (or --brain vision-external)");
        return ExitCode::FAILURE;
    }
    if options.vision_external && !options.execute {
        eprintln!("--vision-external only runs with --execute, so a screenshot is never sent from a demo");
        return ExitCode::FAILURE;
    }
    if options.task && !options.execute {
        eprintln!("--task/--steps require --execute (real observe-act loop)");
        return ExitCode::FAILURE;
    }
    if options.max_steps == 0 || options.max_steps > 100 {
        eprintln!("--max-steps must be 1..=100");
        return ExitCode::FAILURE;
    }
    if options.voice && options.voice_wav.is_some() {
        eprintln!("--voice records the microphone; --voice-wav uses a file; pick one");
        return ExitCode::FAILURE;
    }
    if (options.voice || options.voice_wav.is_some()) && !options.command_words.is_empty() {
        eprintln!("voice input supplies the command; do not also pass command words");
        return ExitCode::FAILURE;
    }
    if options.stt_external && options.stt_cmd.is_some() && env::var("FATADESK_STT_CMD").is_err() {
        eprintln!("--stt-external and --stt-cmd are mutually exclusive");
        return ExitCode::FAILURE;
    }
    // Capture-only mode: save a screenshot locally, send nothing.
    if let Some(path) = &options.screenshot_out {
        if !options.execute && !options.vision_external {
            match capture_screen(1280) {
                Ok(shot) => {
                    if let Err(error) = fs::write(path, &shot.png) {
                        eprintln!("cannot write screenshot: {error}");
                        return ExitCode::FAILURE;
                    }
                    println!("Screenshot saved locally: {} ({}x{}, {} bytes); nothing was sent", path.display(), shot.width, shot.height, shot.png.len());
                    return ExitCode::SUCCESS;
                }
                Err(error) => { eprintln!("{error}"); return ExitCode::FAILURE; }
            }
        }
    }
    // Voice command: push-to-talk recording or a WAV file, transcribed
    // locally by default. The transcript is shown before any execution.
    let mut transcript: Option<String> = None;
    if options.voice || options.voice_wav.is_some() {
        let wav_path = if options.voice {
            let path = env::temp_dir().join("fatadesk-voice-command.wav");
            show_hud(&HudState::new(HudPhase::Listening, format!("recording {}s; speak now", options.voice_seconds)));
            match record_push_to_talk(options.voice_seconds, &path) {
                Ok(info) => eprintln!("Recorded {:.1}s at {} Hz", info.duration_seconds(), info.sample_rate),
                Err(error) => { eprintln!("{error}"); return ExitCode::FAILURE; }
            }
            path
        } else {
            options.voice_wav.clone().unwrap()
        };
        let engine = if options.stt_external {
            let (Some(base_url), Some(model)) = (options.stt_base_url.clone(), options.stt_model.clone()) else {
                eprintln!("--stt-external requires --stt-base-url and --stt-model (or FATADESK_STT_BASE_URL/FATADESK_STT_MODEL); audio would be sent to that endpoint");
                return ExitCode::FAILURE;
            };
            eprintln!("External speech-to-text: audio will be sent to {base_url} (model {model}). This is not offline or private.");
            SttEngine::External { base_url, model }
        } else {
            match options.stt_cmd.clone() {
                Some(command_line) => SttEngine::LocalCommand { command_line },
                None => {
                    eprintln!("No local speech-to-text engine configured. FataDesk does not bundle a speech model yet; install a local engine (for example a Whisper-family CLI with a model you choose) and pass --stt-cmd 'engine {{wav}} {{locale}}' or set FATADESK_STT_CMD. External transcription needs the separate --stt-external opt-in.");
                    return ExitCode::FAILURE;
                }
            }
        };
        show_hud(&HudState::new(HudPhase::Transcribing, "transcribing voice command"));
        match transcribe(&engine, &wav_path, &options.locale) {
            Ok(text) => {
                let mut hud = HudState::new(HudPhase::Planning, "voice command transcribed; shown before execution");
                hud.transcript = Some(text.clone());
                show_hud(&hud);
                println!("Transcript: {text}");
                options.command_words = vec![text.clone()];
                transcript = Some(text);
            }
            Err(error) => { eprintln!("transcription failed, nothing executed: {error}"); return ExitCode::FAILURE; }
        }
    }
    let _ = &transcript;
    if options.external && options.model_path.is_some() {
        eprintln!("--external and --model are mutually exclusive; pick one brain explicitly");
        return ExitCode::FAILURE;
    }
    if options.external && options.bench {
        eprintln!("--bench is refused in external mode: it would bill the user's endpoint");
        return ExitCode::FAILURE;
    }
    if options.execute && options.bench {
        eprintln!("--execute and --bench cannot be combined");
        return ExitCode::FAILURE;
    }
    if options.execute && options.observation_path.is_some() {
        eprintln!("--execute observes the real window; --observation is demo-only");
        return ExitCode::FAILURE;
    }
    if options.execute && options.confirmed {
        eprintln!(
            "--confirmed cannot pre-approve real execution; confirmation is asked in the terminal"
        );
        return ExitCode::FAILURE;
    }
    if options.execute && options.command_words.is_empty() && options.steps.is_none() {
        eprintln!("--execute requires an explicit command, for example: --execute \"Klik Simpan\"");
        return ExitCode::FAILURE;
    }
    let external_config = if options.external {
        match ExternalConfig::from_cli_and_env(
            options.external_base_url.clone(),
            options.external_model.clone(),
        ) {
            Ok(config) => {
                eprintln!(
                    "External model mode: {} at {}. The command and element labels \
                     will be sent to that endpoint (never element values or passwords). \
                     This mode is not offline or private; usage cost is yours.",
                    config.model, config.base_url
                );
                if options.vision_external {
                    eprintln!("VISION EXTERNAL ACTIVE: a screenshot of your screen will be sent to that endpoint at every step. Screen contents, including private text, will be visible to it. The HUD shows VISION ON while this runs.");
                }
                if options.task && options.steps.is_none() {
                    eprintln!("Planner task mode: summaries of earlier steps will be sent to the external endpoint so it can plan the next action.");
                }
                Some(config)
            }
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let observation = if let Some(path) = &options.observation_path {
        match fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| serde_json::from_str::<Observation>(&text).map_err(|e| e.to_string()))
        {
            Ok(observation) => observation,
            Err(error) => {
                eprintln!("invalid observation: {error}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let command = options.command_words.join(" ");
        demo(if command.is_empty() {
            "Klik Simpan".to_string()
        } else {
            command
        })
    };

    // Default stays local (mock demo, or the ONNX Fata-Action via
    // --model / FATADESK_MODEL). External mode runs only with --external
    // and never as a silent fallback.
    let mut onnx_model: Option<OnnxModel> = None;
    if let Some(model_path) = &options.model_path {
        let tokenizer_path = options
            .tokenizer_path
            .clone()
            .unwrap_or_else(|| PathBuf::from("data/generated/fata-action-tokenizer.model"));
        match OnnxModel::load(
            model_path,
            &tokenizer_path,
            options.pointer_mode,
            options.ort_dylib.as_deref(),
        ) {
            Ok(model) => onnx_model = Some(model),
            Err(error) => {
                eprintln!("failed to load ONNX model: {error}");
                return ExitCode::FAILURE;
            }
        }
    }
    let using_onnx = onnx_model.is_some();
    let vision_external = options.vision_external;
    let planner_history = options.task && options.steps.is_none();
    let mut predict = |observation: &Observation| -> Result<ModelOutput, String> {
        if let Some(config) = &external_config {
            // Screenshot only in explicit vision-external mode, captured
            // fresh per step, downscaled, with the HUD indicator on.
            let screenshot = if vision_external {
                let mut hud = HudState::new(HudPhase::VisionActive, "capturing screen for the external vision model you enabled");
                hud.vision_active = true;
                show_hud(&hud);
                match capture_screen(1280) {
                    Ok(shot) => Some(shot.png),
                    Err(error) => {
                        eprintln!("vision capture failed, abstaining instead of executing: {error}");
                        return Ok(fatadesk_external::abstain_output());
                    }
                }
            } else {
                None
            };
            let (output, error) = predict_or_abstain_with(
                config, observation, screenshot.as_deref(), planner_history,
            );
            if let Some(error) = error {
                eprintln!("{error}; abstaining instead of executing");
            }
            return Ok(output);
        }
        match &mut onnx_model {
            Some(model) => model.predict(observation).map_err(|e| e.to_string()),
            None => Ok(mock_model(observation)),
        }
    };

    if options.execute {
        return run_execute(&options, &mut predict);
    }

    if options.bench {
        let iterations = if using_onnx { 100u32 } else { 100_000u32 };
        // Warmup is not timed.
        if using_onnx {
            for _ in 0..3 {
                let _ = predict(&observation);
            }
        }
        let start = Instant::now();
        let mut ok = 0u32;
        for _ in 0..iterations {
            match predict(&observation) {
                Ok(output) => {
                    if guard(&observation, &output, false, 0.70).is_ok() {
                        ok += 1;
                    }
                }
                Err(error) => {
                    eprintln!("prediction failed: {error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let elapsed = start.elapsed();
        println!(
            "bench {}+guard: {} iterations, {} ok, {:.3} ms total, {:.3} ms/decision",
            if using_onnx { "onnx" } else { "mock" },
            iterations,
            ok,
            elapsed.as_secs_f64() * 1000.0,
            elapsed.as_secs_f64() * 1000.0 / iterations as f64
        );
        return ExitCode::SUCCESS;
    }

    let started = Instant::now();
    let output = match predict(&observation) {
        Ok(output) => output,
        Err(error) => {
            eprintln!("prediction failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!("Command  : {}", observation.command);
    println!(
        "Model    : {} ({:.3} ms)",
        serde_json::to_string(&output).unwrap_or_else(|_| format!("{:?}", output)),
        latency_ms
    );
    match guard(&observation, &output, options.confirmed, 0.70) {
        Ok(decision) => {
            println!("Guard    : {:?} (no real click executed)", decision);
            ExitCode::SUCCESS
        }
        Err(error) => {
            println!("Guard    : BLOCKED - {error}");
            ExitCode::FAILURE
        }
    }
}

/// Real agent loop: observe the foreground window through the platform
/// adapter, let the chosen brain decide, guard, confirm in the terminal
/// when required, execute, and observe again. Only reachable with the
/// explicit `--execute` flag.
fn print_step(report: &StepReport) {
    if let Some(observation) = &report.observation {
        println!(
            "Observed : {} / {} ({} elements)",
            observation.app,
            observation.window_title,
            observation.elements.len()
        );
        for element in &observation.elements {
            println!(
                "  [{}] {:?} '{}' enabled={}",
                element.id, element.role, element.label, element.enabled
            );
        }
    }
    if let Some(output) = &report.output {
        println!(
            "Model    : {}",
            serde_json::to_string(output).unwrap_or_else(|_| format!("{output:?}"))
        );
    }
    if report.executed {
        println!("Executed : real action performed through the platform adapter");
        if let Some(after) = &report.after {
            println!(
                "After    : {} / {} ({} elements)",
                after.app,
                after.window_title,
                after.elements.len()
            );
            for element in &after.elements {
                if let Some(value) = &element.value {
                    println!("  [{}] {:?} '{}' value='{value}'", element.id, element.role, element.label);
                }
            }
        }
    } else {
        println!("Result   : {} (no real action executed)", report.reason);
    }
}

fn run_execute(
    options: &Options,
    predict: &mut dyn FnMut(&Observation) -> Result<ModelOutput, String>,
) -> ExitCode {
    let command = options.command_words.join(" ");
    let emergency = EmergencyStop::default();
    // A pre-existing explicit stop file means stop; the default HUD stop
    // file is cleared so a stale file cannot block a new session.
    let stop_file = stop_file_path();
    if env::var_os("FATADESK_EMERGENCY_STOP_FILE").is_some() {
        if stop_file.exists() {
            emergency.stop();
        }
    } else {
        let _ = fs::remove_file(&stop_file);
    }
    let history_path = env::var_os("FATADESK_HISTORY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fatadesk-history.jsonl"));
    let history = LocalHistory::new(&history_path);

    // Physical takeover watch: mouse movement or a key press stops the
    // agent between steps and before execution. --no-takeover disables
    // the pointer/keyboard part; the HUD Stop button and stop file are
    // always honoured through the same emergency flag.
    let watcher = if options.no_takeover {
        None
    } else {
        Some(TakeoverWatcher::start(emergency.clone(), Some(stop_file.clone())))
    };
    let mut hud_child = if options.hud || options.overlay {
        show_hud(&HudState::new(HudPhase::Planning, command.clone()));
        spawn_hud()
    } else {
        None
    };

    let overlay_emergency = emergency.clone();
    let overlay_history = history_path.clone();
    let mut confirmer = |text: &str| -> bool {
        show_hud(&HudState::new(HudPhase::WaitingConfirmation, text.lines().next().unwrap_or("confirmation")));
        if options.overlay {
            match overlay_confirm_outcome(text, Some(&overlay_history), &overlay_emergency) {
                OverlayOutcome::Approved => return true,
                OverlayOutcome::Rejected => return false,
                // Overlay could not be shown: fall back to the terminal.
                OverlayOutcome::Unavailable => {}
            }
        }
        println!("{text}");
        print!("Type yes to execute this action: ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line).is_err() {
            return false;
        }
        line.trim().eq_ignore_ascii_case("yes")
    };
    let mut status = |state: &HudState| show_hud(state);

    macro_rules! run_with_adapter {
        ($adapter:expr) => {{
            let adapter = $adapter;
            if options.task {
                let report: TaskReport = run_task(
                    &adapter,
                    &command,
                    &options.locale,
                    options.max_steps,
                    options.steps.as_deref(),
                    predict,
                    &mut confirmer,
                    &emergency,
                    Some(&history),
                    &mut status,
                );
                for (index, step) in report.steps.iter().enumerate() {
                    println!("--- step {} ---", index + 1);
                    print_step(step);
                }
                println!(
                    "Task     : {} ({} step(s))",
                    report.reason,
                    report.steps.len()
                );
                if report.completed { ExitCode::SUCCESS } else { ExitCode::FAILURE }
            } else {
                let report = run_step(
                    &adapter,
                    &command,
                    &options.locale,
                    predict,
                    &mut confirmer,
                    &emergency,
                    Some(&history),
                );
                print_step(&report);
                if report.executed {
                    ExitCode::SUCCESS
                } else {
                    match report.decision {
                        Some(Decision::Ask) | Some(Decision::Abstain) | Some(Decision::Done) => {
                            ExitCode::SUCCESS
                        }
                        _ => ExitCode::FAILURE,
                    }
                }
            }
        }};
    }

    #[cfg(target_os = "linux")]
    let code = run_with_adapter!(fatadesk_linux::AtspiLinuxAdapter::default());
    #[cfg(windows)]
    let code = run_with_adapter!(fatadesk_windows::UiaWindowsAdapter);
    #[cfg(not(any(target_os = "linux", windows)))]
    let code = {
        eprintln!("--execute is only available on Linux (AT-SPI) and Windows (UI Automation)");
        ExitCode::FAILURE
    };

    if let Some(watcher) = watcher {
        watcher.stop();
    }
    if let Some(child) = hud_child.as_mut() {
        let _ = child.kill();
        let _ = child.wait();
    }
    code
}
