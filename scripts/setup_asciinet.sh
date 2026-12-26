#!/usr/bin/env bash
# Clone the pinned AsciiNet implementation, fetch the monospace font and verify
# the released weights.
# Code:   https://github.com/SamuelReeder/text-to-ascii-ai  (GPL-3.0)
# Weights: https://huggingface.co/SamuelReeder/asciinet      (GPL-3.0)
# Font:   DejaVu Sans Mono (Bitstream Vera / DejaVu licence), fetched from the
#         pinned matplotlib source tree so bare containers have a glyph font.
set -euo pipefail
cd "$(dirname "$0")/.."

PINNED_COMMIT=5ab4da6fb83553ea2a7c6f1296a83d74ea172e90
VENDOR=vendor/text-to-ascii-ai
EXPECTED_SHA=a02a2ce07b3aba49aedbc8265d59a6e2529868c5fb0a2f9e4d03bfbd16e4e830
FONT=.cache/fonts/DejaVuSansMono.ttf
FONT_URL=https://raw.githubusercontent.com/matplotlib/matplotlib/v3.8.4/lib/matplotlib/mpl-data/fonts/ttf/DejaVuSansMono.ttf
FONT_SHA=602ec86b8948cfcd956482fe64f94c36c867770149ef2f791d4613f443bcecb3

mkdir -p "$(dirname "$FONT")"
if [ ! -f "$FONT" ]; then
  curl -fsSL -o "$FONT" "$FONT_URL"
fi
actual_font_sha=$(sha256sum "$FONT" | cut -d' ' -f1)
if [ "$actual_font_sha" != "$FONT_SHA" ]; then
  echo "font hash mismatch: expected $FONT_SHA, got $actual_font_sha" >&2
  exit 1
fi
echo "font  : $FONT ($FONT_SHA)"

if [ ! -d "$VENDOR/.git" ]; then
  mkdir -p vendor
  git clone https://github.com/SamuelReeder/text-to-ascii-ai.git "$VENDOR"
fi
git -C "$VENDOR" fetch --quiet origin "$PINNED_COMMIT" || true
git -C "$VENDOR" checkout --quiet "$PINNED_COMMIT"

export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
python - <<'PY'
import hashlib, sys
sys.path.insert(0, "vendor/text-to-ascii-ai")
from asciiart.neural import find_checkpoint
path = find_checkpoint()
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
print("weights:", path)
print("sha256 :", digest)
expected = "a02a2ce07b3aba49aedbc8265d59a6e2529868c5fb0a2f9e4d03bfbd16e4e830"
if digest != expected:
    raise SystemExit(f"weight hash mismatch: expected {expected}")
print("OK: pinned commit + verified weights")
PY
