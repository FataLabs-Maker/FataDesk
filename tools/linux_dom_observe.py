#!/usr/bin/env python3
"""Early Linux/headless-browser adapter: HTML/DOM -> FataDesk observation JSON.

This is the end-to-end proof path in a VM without a graphical desktop.
Password field values are never read or emitted.
"""
import argparse
import json
from html.parser import HTMLParser
from pathlib import Path


class DomParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements = []
        self.title = ""
        self._capture = None
        self._text = []

    def _add(self, role, label, enabled=True):
        label = " ".join((label or "").split())
        if not label:
            return
        self.elements.append({
            "id": len(self.elements) + 1,
            "role": role,
            "label": label,
            "value": None,
            "enabled": enabled,
            "selected": False,
            "x": 0.5,
            "y": min(0.95, 0.1 + len(self.elements) * 0.08),
        })

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        disabled = "disabled" in attr
        if tag == "title":
            self._capture, self._text = "title", []
        elif tag == "button":
            self._capture, self._text = ("button", disabled), []
        elif tag == "a":
            self._capture, self._text = ("link", disabled), []
        elif tag == "input":
            kind = (attr.get("type") or "text").lower()
            role = {"password": "password_field", "checkbox": "checkbox",
                    "radio": "radio", "submit": "button", "button": "button"}.get(kind, "text_field")
            label = attr.get("aria-label") or attr.get("placeholder") or attr.get("name") or attr.get("value") or kind
            self._add(role, label, not disabled)
        elif tag in {"select", "textarea"}:
            label = attr.get("aria-label") or attr.get("name") or tag
            self._add("text_field", label, not disabled)

    def handle_data(self, data):
        if self._capture:
            self._text.append(data)

    def handle_endtag(self, tag):
        if not self._capture:
            return
        text = " ".join("".join(self._text).split())
        if self._capture == "title" and tag == "title":
            self.title = text
            self._capture = None
        elif isinstance(self._capture, tuple):
            role, disabled = self._capture
            if (role == "button" and tag == "button") or (role == "link" and tag == "a"):
                self._add(role, text, not disabled)
                self._capture = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("html", type=Path)
    parser.add_argument("--command", required=True)
    parser.add_argument("--command-locale", default="id")
    parser.add_argument("--ui-locale", default="id")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dom = DomParser()
    dom.feed(args.html.read_text(encoding="utf-8"))
    observation = {
        "command": args.command,
        "command_locale": args.command_locale,
        "ui_locale": args.ui_locale,
        "app": "Browser (Linux headless)",
        "window_title": dom.title or args.html.name,
        "elements": dom.elements,
        "history": [],
    }
    text = json.dumps(observation, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
