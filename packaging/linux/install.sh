#!/bin/sh
set -eu
PREFIX="${PREFIX:-$HOME/.local}"
mkdir -p "$PREFIX/bin" "$PREFIX/share/applications"
cp fatadesk-cli fatadesk-mcp "$PREFIX/bin/"
cp fatadesk.desktop "$PREFIX/share/applications/"
echo "FataDesk installed in $PREFIX/bin"
