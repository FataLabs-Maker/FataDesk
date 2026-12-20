#!/usr/bin/env python3
"""GTK app for testing the AT-SPI adapter. Clicking Simpan writes the state file."""
import json
import sys

import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk  # noqa: E402

state_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fatadesk-gtk-state.json"
clicks = {"simpan": 0, "hapus": 0}


def save():
    with open(state_path, "w", encoding="utf-8") as handle:
        json.dump(clicks, handle)


win = Gtk.Window(title="FataDesk Uji")
box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
win.add(box)
entry = Gtk.Entry()
entry.set_placeholder_text("Judul")
entry.get_accessible().set_name("Judul")
box.pack_start(entry, False, False, 0)
password = Gtk.Entry()
password.set_visibility(False)
password.set_text("rahasia-uji")
password.get_accessible().set_name("Kata Sandi")
box.pack_start(password, False, False, 0)


def on_simpan(_button):
    clicks["simpan"] += 1
    clicks["judul"] = entry.get_text()
    save()


def on_hapus(_button):
    clicks["hapus"] += 1
    save()


simpan = Gtk.Button(label="Simpan")
simpan.connect("clicked", on_simpan)
box.pack_start(simpan, False, False, 0)
hapus = Gtk.Button(label="Hapus")
hapus.connect("clicked", on_hapus)
box.pack_start(hapus, False, False, 0)
win.connect("destroy", Gtk.main_quit)
win.show_all()
save()
Gtk.main()
