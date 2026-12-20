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
