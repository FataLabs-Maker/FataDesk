# FataDesk Developer Guide

## Architecture

- `fatadesk-core`: observation/action contract, safety guard, mock model.
- `fatadesk-agent`: agent loop (observe -> brain -> guard -> terminal
  confirmation -> adapter execute -> re-observe) over the shared
  `DesktopAdapter` trait; invalid/unsafe decisions abstain or block with
  no adapter action, emergency stop checked before execution, local
  history appended per step.
- `fatadesk-cli`: demo, decision benchmark, and `--execute` real loop
  (opt-in only; `--confirmed` cannot pre-approve real execution).
- `fatadesk-linux`: AT-SPI adapter (observe/click/type via the Python
  helper bridge), implements `DesktopAdapter`.
- `fatadesk-windows`: UI Automation adapter (observe/click/type),
  implements `DesktopAdapter` on the Windows target.
- `fatadesk-ui`: overlay state, confirmation, history, emergency stop.
- `fatadesk-mcp`: stdio MCP server; `fatadesk_execute` exists only with
  `--allow-execute`, confirms with a human at the server terminal
  (`/dev/tty`) or `--overlay` window, never via the MCP client.
- `tools/fatadesk_overlay.py`: Linux GTK overlay (status, confirmation,
  emergency stop, recent history); exit 0 approve, 1 reject/timeout,
  2 emergency stop. Driven by `fatadesk_ui::overlay_confirm`.
- `fatadesk-external`: optional user-chosen external model
  (OpenAI-compatible chat completions via `ureq`/rustls). Off unless the
  CLI gets `--external`; base URL/model from flags or
  `FATADESK_EXTERNAL_BASE_URL` / `FATADESK_EXTERNAL_MODEL`, API key from
  `FATADESK_EXTERNAL_API_KEY` only (never a file, never logged). Request
  payload: command, locales, app, window title, element
  id/role/label/enabled/selected — no element values, no history.
  Responses are schema-validated (`deny_unknown_fields`, target must be
  observed, password target rejected, typed text must be a command
  substring, confidence in 0..=1); any failure abstains. The core guard
  runs unchanged on top. Tests include a local mock-server integration
  test (`crates/fatadesk-external/tests/mock_server.rs`); no real key or
  external network is used in tests.
- `tools/`: Linux DOM/AT-SPI adapters, tokenizer and model training code,
  reference inference (`infer_fata_action.py`), evaluation helpers.
  Training/test datasets are not distributed with this repository.

## Tests

```bash
cargo test
cargo build --release
cargo check -p fatadesk-windows -p fatadesk-agent --target x86_64-pc-windows-gnu
# Real loop, headless: GTK test app under Xvfb + AT-SPI, then
# fatadesk-cli --execute "Klik Simpan" (mock, external mock server, ONNX)
```

## Reference inference

`tools/infer_fata_action.py` is the end-to-end reference the Rust runtime
must mirror when it runs the ONNX model: it imports `encode_example` from
`tools/train_fata_action.py` (serialization is never reimplemented),
decodes all heads, and prints JSON matching the `ModelOutput` contract.
Decoding rules are documented in the file header: pointer argmax reported
only for execute/confirm decisions, span decode restricted to command
tokens and mapped back to an exact command substring, `key` always null
(no head predicts it), confidence = weakest-head softmax probability
(uncalibrated). Pointer pooling: `--pointer-mode segment` (default,
iteration 3 training) or `--pointer-mode first` (iterations 1-2).

```bash
# one observation (file or stdin), with per-head probabilities
.venv/bin/python tools/infer_fata_action.py observation.json --verbose
# single-observation latency
.venv/bin/python tools/infer_fata_action.py observation.json --benchmark 50 --threads 4
# score a labeled validation file (both pointer modes in one pass)
.venv/bin/python tools/infer_fata_action.py \
  --evaluate data/generated/validation-12k-v3.jsonl --batch-size 64 --threads 2
```

## Gate rules

- The model only selects a `target_id` from the runtime observation.
- The safety guard lives outside the model and must not be bypassed by MCP/API.
- External mode is explicit opt-in only (`--external`); never add a silent
  fallback between the local and external model in either direction.
- The locked test set is not used for training or repeated checkpoint selection.
- Language, size, RAM, and latency claims must come from measurements of the
  final artifact.
- Windows must be tested on a real Windows PC; graphical Linux must be tested
  per compositor, especially Wayland.

- `fatadesk-media`: push-to-talk recording (ffmpeg Pulse/ALSA on Linux,
  waveIn on Windows), local-command / external-opt-in speech-to-text,
  screen capture (X11 helper `tools/fatadesk_capture.py`, GDI on
  Windows; Wayland capture is an honest error, not a fake image), PNG
  encoding, and the physical takeover watch. Screenshots are only sent
  in explicit vision-external mode; audio only in explicit
  stt-external mode. Never add silent fallbacks between local and
  external routes.
- Multi-step tasks live in `fatadesk_agent::run_task` (bounded budget,
  re-observe each step, same guard/confirmation per step). Planner
  history is sent only in external task mode.
