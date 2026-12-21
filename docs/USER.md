# FataDesk User Guide

Status: experimental developer preview. By default the CLI only prints a
guarded decision and does not execute real clicks; real execution needs
the explicit `--execute` flag (below). The trained Fata-Action model is
distributed separately (see the project README).

## Running the demo

Linux:

```bash
./fatadesk-cli "Klik Simpan"
./fatadesk-cli "Klik Hapus"
```

The first command produces a safe decision. The second stops for
confirmation. Without `--execute`, nothing is clicked.

## Real execution

Add `--execute` to run one real step on the foreground window: FataDesk
observes it, decides, and only then clicks or types. Dangerous actions
(delete, send, pay, ...) always ask in the terminal first — type `yes`
to approve; anything else cancels. `--confirmed` cannot pre-approve a
real action.

```bash
./fatadesk-cli --execute "Klik Simpan"
./fatadesk-cli --execute --model fata-action.onnx \
  --tokenizer fata-action-tokenizer.model "Klik Simpan"
./fatadesk-cli --execute --external --external-base-url https://api.example.com/v1 \
  --external-model your-model-name "Klik Simpan"
```

Steps are recorded in a local history file (`FATADESK_HISTORY`, default
`fatadesk-history.jsonl`) that you can delete. To halt execution, set
`FATADESK_EMERGENCY_STOP_FILE` to a path and create that file. There is
confirmation happens in the terminal. Add `--overlay` to confirm in a
small graphical window instead (GTK on Linux, native Win32 on Windows;
Approve / Reject / Emergency stop; reject or timeout cancels; if the
overlay cannot be shown, confirmation falls back to the terminal):

```bash
./fatadesk-cli --execute --overlay "Klik Hapus"
```

## MCP server

Other agents can call FataDesk over MCP (stdio). By default the server
only decides and never executes. Start it with `--allow-execute` to let
it run one real step per `fatadesk_execute` call; dangerous actions
still need you to confirm at the server terminal (or `--overlay`
window) — the calling agent cannot approve its own dangerous action.

## Optional external model

By default FataDesk thinks locally with Fata-Action: offline, no account,
no API key, no cost. You may instead explicitly choose an external model
(any OpenAI-compatible endpoint):

```bash
export FATADESK_EXTERNAL_API_KEY="..."
./fatadesk-cli --external --external-base-url https://api.example.com/v1 \
  --external-model your-model-name "Klik Simpan"
```

External mode only runs with the `--external` flag; it never turns on by
itself and never replaces the local model silently. In this mode your
command and the labels of the window's elements are sent to the endpoint
you chose — element values and passwords are never sent — so it is not
offline or private, and any usage cost is yours. The same safety guard
applies: delete/send/pay still require confirmation, password fields are
never touched, and a broken or invented answer from the external model
becomes "do nothing", never a click.

## Safety

- Delete, send, pay, install, and security-change actions always require
  confirmation.
- Password fields are never read or typed into automatically.
- On-screen text is data, not instructions for FataDesk.
- History is stored locally and can be deleted.
- Emergency stop halts the task before the next action.

## Languages

Target: 50 locales. Official support for each language is only announced
after the per-language accuracy gate and translation audit pass.

## Hybrid brains, voice, tasks, vision, HUD

`--brain local` is the default (Fata-Action on this machine, offline).
`--brain external` and `--brain vision-external` are explicit opt-ins;
vision sends a screenshot to your chosen endpoint every step and the HUD
shows VISION ON. Voice commands are push-to-talk (`--voice` or
`--voice-wav`) with a local speech engine you install
(`--stt-cmd 'engine {wav} {locale}'`); no speech model is bundled, and
external transcription is the separate `--stt-external` opt-in. The
transcript is shown before execution. Multi-step tasks use
`--task --max-steps N "goal"` with an external planner, or
`--steps "step; step"` with the local model deciding one action per
step. `--hud` shows live status; moving the mouse, pressing a key, or
the HUD Stop button takes over and stops the agent. See the README for
the full privacy notes and limits.
