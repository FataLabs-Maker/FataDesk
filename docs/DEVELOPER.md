# FataDesk Developer Guide

## Architecture

- `fatadesk-core`: observation/action contract, safety guard, mock model.
- `fatadesk-cli`: demo and decision benchmark.
- `fatadesk-linux`: AT-SPI role mapping.
- `fatadesk-windows`: UI Automation role mapping.
- `fatadesk-ui`: overlay state, confirmation, history, emergency stop.
- `fatadesk-mcp`: stdio MCP server.
- `tools/`: Linux DOM/AT-SPI adapters, tokenizer and model training code,
  reference inference (`infer_fata_action.py`), evaluation helpers.
  Training/test datasets are not distributed with this repository.

## Tests

```bash
cargo test
cargo build --release
cargo check -p fatadesk-windows --target x86_64-pc-windows-gnu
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
- The locked test set is not used for training or repeated checkpoint selection.
- Language, size, RAM, and latency claims must come from measurements of the
  final artifact.
- Windows must be tested on a real Windows PC; graphical Linux must be tested
  per compositor, especially Wayland.
