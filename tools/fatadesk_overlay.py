#!/usr/bin/env python3
"""FataDesk native overlay (Linux GTK 3).

Small always-on-top window showing the current step status, a confirmation
prompt with Approve/Reject buttons, an Emergency stop button, and the last
history entries. It is only a display/confirmation surface: the safety
guard and execution live in the Rust agent loop, and this window cannot
approve anything the guard blocked.

Modes:
  --confirm-text TEXT   Ask the human to approve one action.
                        Exit 0 = approved, 1 = rejected/timeout/closed,
                        2 = emergency stop pressed (also creates the
                        FATADESK_EMERGENCY_STOP_FILE when set).
  --status TEXT         Show status + history until closed (exit 0).
  --hud-file PATH       Live HUD: poll a HudState JSON file written by the
                        agent loop (listening/transcribing/planning/step/
                        confirmation/vision/stopped), show the transcript
                        and a VISION ON indicator, always offer Stop.
                        The window is click-through except the Stop
                        button where the platform allows input shaping.

Options: --history PATH (JSONL, last 5 shown), --timeout SECONDS
(confirmation only; default 60, timeout means reject).
"""
import argparse
import json
import os
import sys

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, GLib  # noqa: E402


def history_lines(path, limit=5):
    if not path or not os.path.exists(path):
        return []
    lines = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    lines.append(line)
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            entry = json.loads(line)
            out.append(
                f"{entry.get('command', '')} -> {entry.get('result', '')}"
            )
        except ValueError:
            out.append(line[:120])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-text", default=None)
    parser.add_argument("--status", default="FataDesk ready")
    parser.add_argument("--history", default=os.environ.get("FATADESK_HISTORY"))
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--hud-file", default=None)
    parser.add_argument("--stop-file", default=os.environ.get("FATADESK_EMERGENCY_STOP_FILE"))
    args = parser.parse_args()

    result = {"code": 1 if args.confirm_text else 0}

    win = Gtk.Window(title="FataDesk")
    win.set_keep_above(True)
    win.set_default_size(360, 240)
    win.set_border_width(10)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
    win.add(box)

    title = Gtk.Label(label="FataDesk")
    title.set_xalign(0)
    box.pack_start(title, False, False, 0)

    status = Gtk.Label(label=args.confirm_text or args.status)
    status.set_xalign(0)
    status.set_line_wrap(True)
    status.get_accessible().set_name("Status")
    box.pack_start(status, False, False, 0)

    recent = history_lines(args.history)
    if recent:
        hist = Gtk.Label(label="Recent:\n" + "\n".join(recent))
        hist.set_xalign(0)
        hist.set_line_wrap(True)
        box.pack_start(hist, False, False, 0)

    def finish(code):
        result["code"] = code
        Gtk.main_quit()

    buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    if args.confirm_text:
        approve = Gtk.Button(label="Approve")
        approve.connect("clicked", lambda _b: finish(0))
        buttons.pack_start(approve, True, True, 0)
        reject = Gtk.Button(label="Reject")
        reject.connect("clicked", lambda _b: finish(1))
        buttons.pack_start(reject, True, True, 0)
        if args.timeout > 0:
            GLib.timeout_add(int(args.timeout * 1000), lambda: finish(1))

    def emergency(_button):
        stop_file = args.stop_file or os.environ.get("FATADESK_EMERGENCY_STOP_FILE")
        if stop_file:
            try:
                with open(stop_file, "w", encoding="utf-8") as handle:
                    handle.write("stop\n")
            except OSError:
                pass
        finish(2)

    stop = Gtk.Button(label="Emergency stop")
    stop.connect("clicked", emergency)
    buttons.pack_start(stop, True, True, 0)
    box.pack_start(buttons, False, False, 0)

    if args.hud_file:
        def poll_hud():
            try:
                with open(args.hud_file, encoding="utf-8") as handle:
                    hud = json.load(handle)
            except (OSError, ValueError):
                return True
            phase = str(hud.get("phase", "")).replace("_", " ")
            lines = [f"FataDesk HUD: {phase}"]
            if hud.get("max_steps"):
                lines.append(f"Step {hud.get('step', 0)}/{hud['max_steps']}")
            if hud.get("vision_active"):
                lines.append("VISION ON - screen is sent to the external model you enabled")
            if hud.get("transcript"):
                lines.append(f'Heard: "{hud["transcript"]}"')
            if hud.get("detail"):
                lines.append(str(hud["detail"]))
            lines.append("Move the mouse, press a key, or press Stop to take over.")
            status.set_text("\n".join(lines))
            return True

        poll_hud()
        GLib.timeout_add(200, poll_hud)

    win.connect("destroy", lambda _w: finish(result["code"]))
    win.show_all()
    if args.hud_file and not args.confirm_text:
        # Click-through HUD: only the Stop button receives input, where
        # the platform supports input shaping (X11). Failure is fine:
        # the small always-on-top window simply stays clickable.
        try:
            import cairo

            alloc = stop.get_allocation()
            region = cairo.Region(cairo.RectangleInt(alloc.x, alloc.y, alloc.width, alloc.height))
            win.get_window().input_shape_combine_region(region, 0, 0)
        except Exception:  # noqa: BLE001 - shaping is best-effort
            pass
    Gtk.main()
    return result["code"]


if __name__ == "__main__":
    sys.exit(main())
