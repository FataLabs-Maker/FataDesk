# FataDesk User Guide

Status: experimental developer preview. The CLI demo uses the mock model
by default and does not execute real clicks; the trained Fata-Action
model is distributed separately (see the project README).

## Running the demo

Linux:

```bash
./fatadesk-cli "Klik Simpan"
./fatadesk-cli "Klik Hapus"
```

The first command produces a safe decision. The second stops for
confirmation. The demo does not execute clicks.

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
