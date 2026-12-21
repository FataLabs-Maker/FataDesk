#!/bin/sh
# Build the repeatable FataDesk Linux x86_64 bundle (local package only;
# publishing a release is a separate, explicit decision).
#
# Contents: fatadesk-cli + fatadesk-mcp, the Fata-Action iteration-4 ONNX
# model and tokenizer, the ONNX Runtime library, the Linux helper tools
# (AT-SPI adapter, overlay/HUD, screen capture), licenses, a short
# README, and SHA256SUMS. No dataset and no training material is bundled.
set -eu
cd "$(dirname "$0")/../.."
ROOT="$PWD"
OUT="${1:-$ROOT/dist-bundle/fatadesk-linux-x86_64}"
MODEL="${FATADESK_BUNDLE_MODEL:-$ROOT/data/generated/fata-action-v4-single.onnx}"
TOKENIZER="${FATADESK_BUNDLE_TOKENIZER:-$ROOT/data/generated/fata-action-tokenizer.model}"
ORT="${FATADESK_BUNDLE_ORT:-$ROOT/dist-bundle/fatadesk-linux-x86_64/libonnxruntime.so}"
export PATH="$HOME/.cargo/bin:$PATH"

cargo build --release -p fatadesk-cli -p fatadesk-mcp
# Preserve the runtime library if it currently lives inside $OUT.
ORT_TMP="$(mktemp)"
cp "$ORT" "$ORT_TMP"
trap 'rm -f "$ORT_TMP"' EXIT
rm -rf "$OUT"
mkdir -p "$OUT/tools" "$OUT/examples"
cp target/release/fatadesk-cli target/release/fatadesk-mcp "$OUT/"
cp "$MODEL" "$OUT/fata-action.onnx"
cp "$TOKENIZER" "$OUT/fata-action-tokenizer.model"
cp "$ORT_TMP" "$OUT/libonnxruntime.so"
cp tools/linux_atspi_adapter.py tools/fatadesk_overlay.py tools/fatadesk_capture.py "$OUT/tools/"
cp examples/gtk_test_app.py "$OUT/examples/"
cp LICENSE "$OUT/LICENSE"
cp packaging/THIRD-PARTY-LICENSES.txt "$OUT/THIRD-PARTY-LICENSES.txt"
cat > "$OUT/README.txt" <<'EOF'
FataDesk experimental Linux x86_64 bundle (local build, not a release).
The release gate has NOT passed; metrics are synthetic-template only and
a real graphical desktop/Wayland is untested. Do not operate a real
desktop unattended. Dangerous actions always ask for confirmation, the
password field is never read or typed, and moving the mouse or pressing
a key takes over from the agent.

Mock demo:      ./fatadesk-cli "Click Save"
Local model:    ORT_DYLIB_PATH=$PWD/libonnxruntime.so ./fatadesk-cli --brain local --model fata-action.onnx --tokenizer fata-action-tokenizer.model "Klik Simpan"
Real execution: add --execute --hud (opt-in; --overlay for graphical
                confirmation). Helper paths default to tools/ relative
                to the working directory; run from this folder or set
                FATADESK_ATSPI_HELPER / FATADESK_OVERLAY_SCRIPT /
                FATADESK_CAPTURE_HELPER.
Voice command:  --voice (push-to-talk) or --voice-wav file.wav, with a
                local speech engine you install: --stt-cmd 'engine {wav} {locale}'.
                No speech model is bundled. External transcription is
                the separate --stt-external opt-in.
Multi-step:     --task --max-steps 10 "goal" with an external planner, or
                --steps "Klik Judul; Ketik halo; Klik Simpan" locally.
External brain: --brain external with FATADESK_EXTERNAL_API_KEY in the
                environment. Screen vision is the separate
                --brain vision-external opt-in; the HUD shows VISION ON.
Screenshot:     --screenshot-out screen.png saves locally, sends nothing.
MCP server:     ./fatadesk-mcp (execute tool only with --allow-execute).
License: Apache-2.0. Model: Fata-Action iteration 4.
EOF
cat > "$OUT/run-fatadesk.sh" <<'EOF'
#!/bin/sh
# Run the bundled CLI with the local model and bundled helpers.
set -eu
cd "$(dirname "$0")"
export ORT_DYLIB_PATH="$PWD/libonnxruntime.so"
export FATADESK_ATSPI_HELPER="$PWD/tools/linux_atspi_adapter.py"
export FATADESK_OVERLAY_SCRIPT="$PWD/tools/fatadesk_overlay.py"
export FATADESK_CAPTURE_HELPER="$PWD/tools/fatadesk_capture.py"
exec ./fatadesk-cli --model fata-action.onnx --tokenizer fata-action-tokenizer.model "$@"
EOF
chmod +x "$OUT/run-fatadesk.sh" "$OUT/fatadesk-cli" "$OUT/fatadesk-mcp"
(cd "$OUT" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt)
tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "Bundle: $OUT"
echo "Archive: $OUT.tar.gz"
du -sh "$OUT" "$OUT.tar.gz"
