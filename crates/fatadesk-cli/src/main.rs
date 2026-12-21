use fatadesk_agent::run_step;
use fatadesk_core::{guard, mock_model, Decision, Element, ModelOutput, Observation, Role};
use fatadesk_external::{predict_or_abstain, ExternalConfig};
use fatadesk_model::{OnnxModel, PointerMode};
use fatadesk_ui::{overlay_confirm_outcome, EmergencyStop, LocalHistory, OverlayOutcome};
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

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let options = match parse_args(&args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };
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
    if options.execute && options.command_words.is_empty() {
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
    let mut predict = |observation: &Observation| -> Result<ModelOutput, String> {
        if let Some(config) = &external_config {
            let (output, error) = predict_or_abstain(config, observation);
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
fn run_execute(
    options: &Options,
    predict: &mut dyn FnMut(&Observation) -> Result<ModelOutput, String>,
) -> ExitCode {
    let command = options.command_words.join(" ");
    let emergency = EmergencyStop::default();
    if let Ok(stop_file) = env::var("FATADESK_EMERGENCY_STOP_FILE") {
        if PathBuf::from(&stop_file).exists() {
            emergency.stop();
        }
    }
    let history_path = env::var_os("FATADESK_HISTORY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fatadesk-history.jsonl"));
    let history = LocalHistory::new(&history_path);

    let overlay_emergency = emergency.clone();
    let overlay_history = history_path.clone();
    let mut confirmer = |text: &str| -> bool {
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

    #[cfg(target_os = "linux")]
    let report = {
        let adapter = fatadesk_linux::AtspiLinuxAdapter::default();
        run_step(
            &adapter,
            &command,
            &options.locale,
            predict,
            &mut confirmer,
            &emergency,
            Some(&history),
        )
    };
    #[cfg(windows)]
    let report = {
        let adapter = fatadesk_windows::UiaWindowsAdapter;
        run_step(
            &adapter,
            &command,
            &options.locale,
            predict,
            &mut confirmer,
            &emergency,
            Some(&history),
        )
    };
    #[cfg(not(any(target_os = "linux", windows)))]
    let report = {
        eprintln!("--execute is only available on Linux (AT-SPI) and Windows (UI Automation)");
        return ExitCode::FAILURE;
    };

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
        ExitCode::SUCCESS
    } else {
        println!("Result   : {} (no real action executed)", report.reason);
        match report.decision {
            Some(Decision::Ask) | Some(Decision::Abstain) | Some(Decision::Done) => {
                ExitCode::SUCCESS
            }
            _ => ExitCode::FAILURE,
        }
    }
}
