#!/usr/bin/env bash
# Download the local inpainting model (big-lama, ~196 MB) into backend/models/.
# Source: the lama-cleaner / IOPaint model release (TorchScript export of LaMa, Apache-2.0).
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/backend/models"
URL="https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
MD5="e3aa4aaa15225a33ec84f9f4bc47e500"

mkdir -p "$DEST"
if [[ -f "$DEST/big-lama.pt" ]] && [[ "$(md5 -q "$DEST/big-lama.pt" 2>/dev/null || md5sum "$DEST/big-lama.pt" | cut -d' ' -f1)" == "$MD5" ]]; then
  echo "big-lama.pt already present and verified."
  exit 0
fi
echo "Downloading big-lama.pt…"
curl -L --fail --progress-bar -o "$DEST/big-lama.pt.part" "$URL"
GOT="$(md5 -q "$DEST/big-lama.pt.part" 2>/dev/null || md5sum "$DEST/big-lama.pt.part" | cut -d' ' -f1)"
if [[ "$GOT" != "$MD5" ]]; then
  echo "Checksum mismatch ($GOT != $MD5); aborting." >&2
  rm -f "$DEST/big-lama.pt.part"
  exit 1
fi
mv "$DEST/big-lama.pt.part" "$DEST/big-lama.pt"
echo "Saved to $DEST/big-lama.pt"
