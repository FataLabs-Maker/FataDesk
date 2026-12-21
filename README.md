# FataDesk — ⚠️ EXPERIMENTAL

> **Experimental release (v0.1.0-experimental).** The public release gate has
> NOT passed; this release is published with those limitations stated plainly:
> metrics are on synthetic template data only, real-UI performance is
> unproven, locked test v4 decision accuracy is 0.9480 and risk 0.9850, the
> confirmation guard is mandatory, the Windows installer is untested on a
> real user's PC, the Linux graphical overlay is proven only
> headless and the Windows overlay is cross-compile checked only, and the CLI
> defaults to a mock model. Do not rely on FataDesk to operate a real desktop
> unattended.

FataDesk is an experimental, local desktop-agent application for Windows and
Linux. Its action model, **Fata-Action**, reads a user command plus the
accessibility-tree elements of the current window (AT-SPI on Linux, UI
Automation on Windows) and predicts one constrained desktop action: which
element to click or type into, whether to execute, ask, abstain, or ask for
confirmation, and how risky the action is. The model can only point at an
element that was actually observed; it cannot invent a target.

See Limitations below for the full list.

Model weights are distributed separately on Hugging Face:
https://huggingface.co/FataLabs/Fata-Action . Training and test datasets are
not distributed.

## Architecture

- `crates/fatadesk-core` — observation/action contract, the safety guard
  (outside the model), and a mock model for testing.
- `crates/fatadesk-model` — Fata-Action ONNX runtime (ONNX Runtime is loaded
  dynamically; the runtime library must be bundled/supplied for a release)
  plus the SentencePiece tokenizer.
- `crates/fatadesk-agent` — the agent loop: observe the real window, ask
  the chosen brain, run the safety guard, confirm in the terminal when
  required, execute through the platform adapter, then observe again.
- `crates/fatadesk-cli` — CLI. The mock model is the default; the ONNX
  model is opt-in via `--model` / `FATADESK_MODEL`, an external model via
  `--external`, and real execution via `--execute` (see below). Without
  `--execute` nothing is ever clicked or typed.
- `crates/fatadesk-external` — optional user-chosen external model mode
  (OpenAI-compatible chat completions). Off by default; see below.
- `crates/fatadesk-linux` / `crates/fatadesk-windows` — AT-SPI and UI
  Automation adapters (observe, click, type).
- `crates/fatadesk-ui` — overlay state, terminal/overlay confirmation,
  history, emergency stop. Graphical overlay: `tools/fatadesk_overlay.py`
  (GTK 3) on Linux, native Win32 window on Windows.
- `crates/fatadesk-media` — push-to-talk voice recording, local/external
  speech-to-text interface, screen capture, and the physical takeover
  watch (mouse/keyboard activity stops the agent).
- `crates/fatadesk-mcp` — stdio MCP server: decision tool by default,
  plus an opt-in execution tool on the same agent loop (see below).
- `tools/` — reference inference (`infer_fata_action.py`), training code,
  Linux adapters, and evaluation helpers. Datasets are not included.
- `data/languages.json` — the 50 template locales used in training data.
  These are basic templates that have **not** been audited by native
  speakers; this is not a claim of support for 50 languages.

Fata-Action itself is a small transformer encoder (8 layers, hidden size 384,
6 attention heads, 512-token context, **16,704,790 parameters**) with five
heads: action, decision (execute / ask / abstain / confirm), risk, element
pointer, and text span. Tokenizer: SentencePiece BPE, 6,000-token vocabulary
with byte fallback. The current checkpoint is iteration 4.

## Build and test

```bash
cargo test --workspace
cargo build --release
cargo run -p fatadesk-cli -- "Click Save"          # mock model demo
cargo run -p fatadesk-cli -- --model fata-action.onnx \
  --tokenizer fata-action-tokenizer.model "Click Save"
```

Reference inference in Python (observation JSON in, decision JSON out):

```bash
python3 tools/infer_fata_action.py --model fata-action.onnx \
  --tokenizer fata-action-tokenizer.model observation.json --verbose
```

See [docs/USER.md](docs/USER.md) and [docs/DEVELOPER.md](docs/DEVELOPER.md).

## Real execution (`--execute`, opt-in)

Without `--execute` the CLI only prints a guarded decision and never
touches a real window. With `--execute` it runs one real agent step on
the foreground window: observe through the platform adapter (AT-SPI on
Linux via `tools/linux_atspi_adapter.py`, UI Automation on Windows),
decide with the chosen brain, guard, ask for terminal confirmation when
the action is dangerous or the decision is `confirm`, execute the click
or typing, then observe again. This works with every brain:

```bash
# local Fata-Action (default brain; ONNX Runtime library required)
cargo run -p fatadesk-cli -- --execute --model fata-action.onnx \
  --tokenizer fata-action-tokenizer.model "Klik Simpan"
# user-chosen external model
cargo run -p fatadesk-cli -- --execute --external \
  --external-base-url https://api.example.com/v1 \
  --external-model your-model-name "Klik Simpan"
# mock brain, for adapter testing only
cargo run -p fatadesk-cli -- --execute "Klik Simpan"
```

Safety in execute mode: `--confirmed` cannot pre-approve a real action
(confirmation is always asked in the terminal, type `yes`), password
fields are never read or typed into, typed text must be an exact
substring of your command, an invalid model answer abstains, and only an
element from the same observation can be acted on. Steps are appended
to a local history file (`FATADESK_HISTORY`, default
`fatadesk-history.jsonl`); set `FATADESK_EMERGENCY_STOP_FILE` to a path
and create that file to halt execution. `--locale` sets the command
locale (default `id`).

Verified headless on Linux (GTK test app under Xvfb): mock, external
(mock server), and local ONNX brains each performed a real click, typing
into a text field worked, and a delete click was blocked pending
confirmation for both the mock and external brains. A real graphical
desktop/Wayland and a real Windows PC are still untested.

### Graphical overlay confirmation (`--overlay`)

Add `--overlay` to `--execute` to confirm dangerous actions in a small
always-on-top window (GTK on Linux, native Win32 on Windows; status,
exact confirmation text, Approve / Reject / Emergency stop buttons,
recent history) instead of the
terminal: `cargo run -p fatadesk-cli -- --execute --overlay "Klik Hapus"`.
Reject, timeout (60 s), or closing the window means nothing executes;
Emergency stop also creates the `FATADESK_EMERGENCY_STOP_FILE`. Without
`--overlay` behavior is unchanged. Verified headless under Xvfb: the
overlay rendered, Approve executed a delete click, Reject and Emergency
stop did not. The Windows Win32 renderer has the same interface and
cross-compiles, but has not been run on a real Windows PC yet. If the
overlay cannot be shown at all, confirmation falls back to the
terminal; an explicit Reject never falls back.

## Hybrid brains, voice, multi-step tasks, screen vision, HUD

One explicit brain choice, never a silent fallback:

```bash
--brain local            # default: Fata-Action on this machine (offline)
--brain external         # user-chosen OpenAI-compatible model (opt-in)
--brain vision-external  # external model + screenshot each step (opt-in)
--brain mock             # adapter testing only
```

### Voice commands (push-to-talk)

`--voice` records the microphone only while recording
(`--voice-seconds`, default 5; ffmpeg PulseAudio/ALSA on Linux, native
waveIn on Windows); `--voice-wav file.wav` uses a file instead. There is
no always-listening mode. The transcript is printed and shown in the HUD
before anything executes, and dangerous actions still ask confirmation.

Transcription is **local by default** through an engine you install and
choose, for example a Whisper-family CLI with a model whose license and
language support you have verified:

```bash
cargo run -p fatadesk-cli -- --execute --hud --voice \
  --stt-cmd 'your-stt-engine {wav} {locale}' --locale id
# or: export FATADESK_STT_CMD='your-stt-engine {wav} {locale}'
```

The engine receives the WAV path and locale and must print only the
transcript. **FataDesk does not bundle a speech model or engine yet** —
no small, clearly-licensed model with verified Indonesian support was
bundled in this build, so voice recognition quality depends entirely on
the engine you supply. External transcription (OpenAI-compatible
`/audio/transcriptions`) is a separate explicit opt-in
(`--stt-external --stt-base-url ... --stt-model ...`, key from
`FATADESK_STT_API_KEY`); your audio then leaves the machine. It is never
used silently.

### Multi-step tasks

`--task --max-steps N "goal"` runs a bounded observe-decide-guard-
confirm-execute loop. With an external brain the model plans each next
action from the goal plus summaries of earlier steps (those summaries
are sent to the endpoint in this mode only). The local Fata-Action model
decides one action per step and **cannot plan like an LLM**; locally,
supply the steps yourself:

```bash
cargo run -p fatadesk-cli -- --execute --hud \
  --steps "Klik Judul; Ketik halo; Klik Simpan"
```

The loop stops on done/ask/abstain, a rejected confirmation, a guard
block, the step budget, or your takeover. Every step passes the same
guard and dangerous-action confirmation; a planner cannot approve its
own action.

### Screen vision (external, opt-in per session)

`--brain vision-external --execute` captures the screen at every step
(downscaled to at most 1280 px wide) and sends the PNG to the external
endpoint you chose. **Screen contents, including private text, become
visible to that endpoint.** The HUD shows `VISION ON` while it runs.
The local default brain never captures or sends the screen.
`--screenshot-out screen.png` (without `--execute`) only saves a
screenshot locally and sends nothing. Linux capture reads the X11 root
window via `tools/fatadesk_capture.py`; on Wayland it reports the limit
(portal ScreenCast is not implemented) instead of faking an image. The
HUD window may appear in a capture. Windows capture uses GDI BitBlt and
is cross-compile checked only.

### HUD status and fast takeover

`--hud` shows a small always-on-top status window (Linux GTK; status
text in the terminal on Windows, where a persistent HUD window is not
built yet): listening, transcribing, planning, step N of M, waiting for
confirmation, vision active, stopped/done, plus the voice transcript.
On Linux the HUD is click-through except its Stop button where input
shaping is available. **Takeover:** moving the mouse or pressing a key
stops the agent before the next action (X11 pointer/keymap polling on
Linux, cursor/async-key polling on Windows), as do the HUD Stop button
and the emergency-stop file. `--no-takeover` disables only the
pointer/keyboard watch. Takeover is proven programmatically (stop file
and headless tests); behaviour on a real graphical desktop is untested.

### Local packages

`packaging/linux/make-bundle.sh` builds a repeatable Linux x86_64 bundle
(CLI + MCP binaries, Fata-Action iteration-4 ONNX model and tokenizer,
ONNX Runtime library, helper tools, licenses, README, SHA256SUMS) and a
`.tar.gz` archive, locally only. `packaging/windows/fatadesk.nsi` is the
NSIS installer script; it includes the same model/runtime/license files
when they are staged beside the executables (`/nonfatal` otherwise).
No package is published as a release asset by these scripts, and the
Windows installer remains untested on a user's real PC.


## MCP server

`fatadesk-mcp` speaks MCP over stdio. By default it exposes only
`fatadesk_decide` (decision, never executes). Start it with
`--allow-execute` to also expose `fatadesk_execute`, which runs one real
agent step on the same loop as the CLI (observe, brain, guard, human
confirmation, adapter, observe again):

```bash
cargo run -p fatadesk-mcp -- --allow-execute            # mock brain
cargo run -p fatadesk-mcp -- --allow-execute --overlay \
  --model fata-action.onnx --tokenizer fata-action-tokenizer.model
cargo run -p fatadesk-mcp -- --allow-execute --external \
  --external-base-url https://api.example.com/v1 --external-model your-model
```

Dangerous/confirm actions require a human at the server's own terminal
(`/dev/tty`) or, with `--overlay`, in the graphical overlay. The calling
MCP client cannot approve its own dangerous action; with no terminal
available the action is refused. Password targets are rejected, and the
emergency stop file and local history apply as in the CLI. Verified
headless under Xvfb with the mock brain: execute clicked Save for real,
a delete without human confirmation did not execute, and overlay
Approve/Reject/Emergency-stop behaved as above.

## Optional external model mode

Fata-Action local is the default brain: offline, no API key, no cost. If
you prefer, you can explicitly choose an external model instead — any
OpenAI-compatible chat-completions endpoint:

```bash
export FATADESK_EXTERNAL_API_KEY="..."   # environment only, never a file
cargo run -p fatadesk-cli -- --external \
  --external-base-url https://api.example.com/v1 \
  --external-model your-model-name "Click Save"
```

`FATADESK_EXTERNAL_BASE_URL` and `FATADESK_EXTERNAL_MODEL` may supply the
URL and model, but setting them alone never enables external mode: the
`--external` flag is required, and there is no silent fallback from local
to external (or the reverse). `--external` and `--model` are mutually
exclusive, and `--bench` is refused in external mode so a benchmark cannot
bill your endpoint.

What is sent to the endpoint: the command, command/UI locales, app name,
window title, and each element's id, role, label, enabled, and selected
flags. Element values are never sent — password values in particular.
History is not sent in single-step mode; in planner task mode the step
summaries are sent, and in vision-external mode a screenshot is sent, as
documented above. The API key is read from the environment only; it
is never stored in a config file or printed.

External mode is **not** offline or private, and usage cost is yours. The
external model's output must match the same decision contract as
Fata-Action and is validated strictly: malformed JSON, an invented
element id, a password-field target, or typed text that is not an exact
substring of your command all become an abstain, never an execute. The
deterministic safety guard still runs on top of the external decision and
cannot be bypassed by it — a delete the model calls "safe" still requires
your confirmation. No performance claim is made for any external model;
none has been measured here.

## Measured results (synthetic templates only)

All numbers below are on held-out **synthetic template** data, not on real
applications. They are an upper bound, not real-world performance.

Locked test v4 (25,000 examples, first and only use on 20 December 2026;
the set is now spent and is not used for tuning):

| Head | Accuracy |
|---|---|
| action | 1.0000 |
| decision | 0.9480 (weakest class: ask, 0.8054) |
| risk | 0.9850 |
| element pointer | 0.9951 |
| text span | 0.9996 |

Calibration: ECE 0.0443, with 29 errors made at confidence ≥ 0.99. The model
is therefore **not** well calibrated at high confidence, which is why the
confirmation guard below is mandatory.

Validation v4: action 1.0000, decision 0.9508, risk 0.9866, pointer 0.9967,
span 0.9992. Robustness (pointer): lower/upper case 0.9962, typos 0.9423,
quoted labels 1.0000.

## Safety

- A deterministic safety guard outside the model validates every prediction:
  the target must exist in the observation, must be enabled, typed text must
  be an exact substring of the user's command, and on-screen text is treated
  as data, never as instructions.
- Password fields are never read and never typed into; adapters reject them.
- Dangerous actions (delete, send, pay, install, security changes, closing
  without saving) always require explicit user confirmation. Given the
  calibration figures above, confirmation must stay enabled.
- Emergency stop halts the task before the next action. History is local.

## Limitations

- The public release gate has not passed.
- Real-UI performance is unproven. The `--execute` loop is proven only
  headless under Xvfb on a GTK test app (graphical desktop / Wayland
  untested). Windows UI Automation observe/type/click is proven in CI on
  a test window (password typing rejected) and the Windows adapter plus
  agent loop cross-compile, but the loop has not run on a real Windows
  PC; the NSIS installer (637 KB) has not yet been run on one either.
- The Linux graphical overlay is proven only headless under Xvfb; the
  Windows Win32 overlay renderer cross-compiles but has not run on a
  real Windows PC. The CLI still defaults
  to the mock model
  (external mode is opt-in and unmeasured; see above);
  ONNX Runtime must be bundled for a release build.
- The decision head is the weak point (ask class 0.8054 on the locked test);
  confidence is not calibrated (see above).
- Training templates cover 50 locales but translations have not been audited
  by native speakers.
- Voice recognition has no bundled model/engine yet (see above); screen
  vision and external planning are unmeasured and depend on the endpoint
  you choose; Wayland screen capture is not implemented; the persistent
  HUD window exists on Linux only.
- An INT8-quantized model (17.5 MB) exists experimentally but is **not**
  adopted: it fails at batch size > 1 and its Rust latency/RAM are unmeasured.
  It is not part of this release.

## License

Apache License 2.0. See [LICENSE](LICENSE).
Copyright 2026 Fata Research Labs (FataLabs).
