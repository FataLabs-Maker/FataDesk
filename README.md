# FataDesk — ⚠️ EXPERIMENTAL

> **Experimental release (v0.1.0-experimental).** The public release gate has
> NOT passed; this release is published with those limitations stated plainly:
> metrics are on synthetic template data only, real-UI performance is
> unproven, locked test v4 decision accuracy is 0.9480 and risk 0.9850, the
> confirmation guard is mandatory, no installer is included in this
> release (source and model only), there is no native graphical overlay yet, and the CLI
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
not distributed. This release contains source code and model weights only;
no installer is included.

## Architecture

- `crates/fatadesk-core` — observation/action contract, the safety guard
  (outside the model), and a mock model for testing.
- `crates/fatadesk-model` — Fata-Action ONNX runtime (ONNX Runtime is loaded
  dynamically; the runtime library must be bundled/supplied for a release)
  plus the SentencePiece tokenizer.
- `crates/fatadesk-cli` — CLI demo. The mock model is the default; the ONNX
  model is opt-in via `--model` / `FATADESK_MODEL`. The demo does not execute
  real clicks.
- `crates/fatadesk-linux` / `crates/fatadesk-windows` — AT-SPI and UI
  Automation adapters (observe, click, type).
- `crates/fatadesk-ui` — overlay state, confirmation, history, emergency stop
  (state logic; no native graphical overlay yet).
- `crates/fatadesk-mcp` — stdio MCP server exposing the decision tool.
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
- Real-UI performance is unproven. Linux AT-SPI click/type is proven only
  headless under Xvfb (graphical desktop / Wayland untested). Windows UI
  Automation observe/type/click is proven in CI on a test window (password
  typing rejected). No installer is included in this release; the NSIS
  packaging script is in `packaging/windows/` and a built installer has not
  yet been run on a real user's Windows PC.
- No native graphical overlay yet; the CLI still defaults to the mock model;
  ONNX Runtime must be bundled for a release build.
- The decision head is the weak point (ask class 0.8054 on the locked test);
  confidence is not calibrated (see above).
- Training templates cover 50 locales but translations have not been audited
  by native speakers.
- An INT8-quantized model (17.5 MB) exists experimentally but is **not**
  adopted: it fails at batch size > 1 and its Rust latency/RAM are unmeasured.
  It is not part of this release.

## License

Apache License 2.0. See [LICENSE](LICENSE).
Copyright 2026 Fata Research Labs (FataLabs).
