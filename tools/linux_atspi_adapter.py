#!/usr/bin/env python3
"""Real Linux click adapter via AT-SPI.

observe: print the FataDesk Observation JSON from the active desktop app.
click/type: execute an AT-SPI action on an element from the last
observation (same traversal order), then print the observation after
the action.

Password field values are never read.
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings("ignore")

import gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi  # noqa: E402

ROLE_MAP = {
    "push button": "button", "toggle button": "button", "link": "link",
    "text": "text_field", "entry": "text_field",
    "password text": "password_field", "check box": "checkbox",
    "radio button": "radio", "menu item": "menu_item",
    "page tab": "tab", "list item": "list_item",
}
INTERESTING = set(ROLE_MAP)


def walk(node, depth=0):
    yield node
    if depth > 30:
        return
    try:
        count = node.get_child_count()
    except Exception:
        return
    for i in range(count):
        try:
            child = node.get_child_at_index(i)
        except Exception:
            child = None
        if child is not None:
            yield from walk(child, depth + 1)


def collect():
    """Return (app_name, window_title, [(node, element_dict), ...])."""
    desktop = Atspi.get_desktop(0)
    best = None
    for app in walk(desktop):
        try:
            role = app.get_role_name()
        except Exception:
            continue
        if role != "frame":
            continue
        items = []
        try:
            frame_extents = app.get_extents(Atspi.CoordType.SCREEN)
        except Exception:
            frame_extents = None
        for node in walk(app):
            try:
                node_role = node.get_role_name()
            except Exception:
                continue
            if node_role not in INTERESTING:
                continue
            try:
                states = node.get_state_set()
                enabled = states.contains(Atspi.StateType.ENABLED)
                selected = states.contains(Atspi.StateType.SELECTED) or \
                    states.contains(Atspi.StateType.CHECKED)
                name = node.get_name() or ""
                x = y = 0.0
                if frame_extents and frame_extents.width > 0:
                    ext = node.get_extents(Atspi.CoordType.SCREEN)
                    x = (ext.x + ext.width / 2 - frame_extents.x) / frame_extents.width
                    y = (ext.y + ext.height / 2 - frame_extents.y) / frame_extents.height
                value = None
                if node_role in ("text", "entry"):
                    try:
                        value = node.get_text(0, -1) or None
                    except Exception:
                        value = None
            except Exception:
                continue
            items.append((node, {
                "id": len(items) + 1,
                "role": ROLE_MAP[node_role],
                "label": name,
                "value": value,
                "enabled": bool(enabled),
                "selected": bool(selected),
                "x": max(0.0, min(1.0, x)),
                "y": max(0.0, min(1.0, y)),
            }))
        if items and (best is None or len(items) > len(best[2])):
            try:
                app_name = app.get_application().get_name() or ""
            except Exception:
                app_name = ""
            best = (app_name, app.get_name() or "", items)
    return best or ("", "", [])


def observe(command, locale):
    app, title, items = collect()
    return {
        "command": command, "command_locale": locale, "ui_locale": None,
        "app": app, "window_title": title,
        "elements": [element for _, element in items], "history": [],
    }


def find(element_id):
    _, _, items = collect()
    for node, element in items:
        if element["id"] == element_id:
            return node, element
    return None, None


def do_click(node):
    n_actions = node.get_n_actions()
    chosen = 0
    for i in range(n_actions):
        name = (node.get_action_name(i) or "").lower()
        if name in ("click", "press", "activate", "toggle"):
            chosen = i
            break
    return bool(node.do_action(chosen))


def do_type(node, text):
    try:
        return bool(node.set_text_contents(text))
    except Exception:
        pass
    try:
        node.grab_focus()
        return bool(node.insert_text(0, text, len(text)))
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_obs = sub.add_parser("observe")
    p_obs.add_argument("--command", default="")
    p_obs.add_argument("--locale", default="id")
    p_click = sub.add_parser("click")
    p_click.add_argument("--element-id", type=int, required=True)
    p_type = sub.add_parser("type")
    p_type.add_argument("--element-id", type=int, required=True)
    p_type.add_argument("--text", required=True)
    args = parser.parse_args()

    Atspi.init()
    if args.cmd == "observe":
        print(json.dumps(observe(args.command, args.locale), ensure_ascii=False))
        return
    node, element = find(args.element_id)
    if node is None:
        print(json.dumps({"ok": False, "error": "element_not_found"}))
        sys.exit(1)
    if element["role"] == "password_field":
        print(json.dumps({"ok": False, "error": "password_forbidden"}))
        sys.exit(1)
    ok = do_click(node) if args.cmd == "click" else do_type(node, args.text)
    print(json.dumps({"ok": ok, "element": element,
                      "after": observe("", "id")}, ensure_ascii=False))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
