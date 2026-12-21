#!/usr/bin/env python3
"""FataDesk screen capture helper (Linux).

Writes the X11 root window as a binary PPM (P6) to stdout. On Wayland,
GDK cannot read other windows' pixels, so this exits with an error that
names the limit instead of returning a blank or fake image; a portal-based
capture (xdg-desktop-portal ScreenCast) is future work.

The image is never sent anywhere by this helper. The Rust caller only
forwards it to an external vision model when the user explicitly enabled
that mode for the session.
"""
import os
import sys


def main():
    if os.environ.get("XDG_SESSION_TYPE") == "wayland" and not os.environ.get("DISPLAY"):
        print(
            "Wayland session without X11: screen capture needs the "
            "xdg-desktop-portal ScreenCast permission flow, which "
            "FataDesk does not implement yet",
            file=sys.stderr,
        )
        return 3
    try:
        import gi

        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk
    except Exception as error:  # noqa: BLE001 - report, never fake pixels
        print(f"GTK/GDK unavailable for capture: {error}", file=sys.stderr)
        return 3
    display = Gdk.Display.get_default()
    if display is None:
        print("no display available for capture (DISPLAY unset?)", file=sys.stderr)
        return 3
    root = display.get_default_screen().get_root_window()
    width = root.get_width()
    height = root.get_height()
    pixbuf = Gdk.pixbuf_get_from_window(root, 0, 0, width, height)
    if pixbuf is None:
        print("GDK returned no pixels for the root window", file=sys.stderr)
        return 3
    channels = pixbuf.get_n_channels()
    rowstride = pixbuf.get_rowstride()
    pixels = pixbuf.get_pixels()
    out = sys.stdout.buffer
    out.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
    if channels == 3 and rowstride == width * 3:
        out.write(pixels[: width * height * 3])
    else:
        # Strip alpha/padding row by row.
        for y in range(height):
            row = pixels[y * rowstride : y * rowstride + width * channels]
            if channels == 3:
                out.write(row)
            else:
                rgb = bytearray(width * 3)
                rgb[0::3] = row[0::channels]
                rgb[1::3] = row[1::channels]
                rgb[2::3] = row[2::channels]
                out.write(rgb)
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
