#!/usr/bin/env bash
# Clone the pinned AsciiNet implementation and verify the released weights.
# Code:   https://github.com/SamuelReeder/text-to-ascii-ai  (GPL-3.0)
# Weights: https://huggingface.co/SamuelReeder/asciinet      (GPL-3.0)
set -euo pipefail
cd "$(dirname "$0")/.."

PINNED_COMMIT=5ab4da6fb83553ea2a7c6f1296a83d74ea172e90
VENDOR=vendor/text-to-ascii-ai
EXPECTED_SHA=a02a2ce07b3aba49aedbc8265d59a6e2529868c5fb0a2f9e4d03bfbd16e4e830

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
