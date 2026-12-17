#!/usr/bin/env bash
# Download the local models into backend/models/ (all git-ignored), verifying each checksum.
#
#   big-lama.pt                    ~196 MB  watermark inpainting (LaMa, Apache-2.0; IOPaint TorchScript export)
#   realesr-animevideov3.pth         ~2 MB  "Fast" upscaler (Real-ESRGAN light video model, BSD-3-Clause)
#   realesr-general-x4v3.pth         ~5 MB  "Best quality" upscaler (Real-ESRGAN general model, BSD-3-Clause)
#   realesr-general-wdn-x4v3.pth     ~5 MB  "detail strength" twin of the above
#   GFPGANv1.4.pth                 ~333 MB  face restoration while upscaling (GFPGAN, Apache-2.0)
#   detection_Resnet50_Final.pth   ~104 MB  face detector for GFPGAN (RetinaFace via facexlib, MIT)
#
# Pass --no-faces to skip the two face models (the "Restore faces" option is then disabled).
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/backend/models"
mkdir -p "$DEST"

sha256() { shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1 || sha256sum "$1" | cut -d' ' -f1; }
md5sum_() { md5 -q "$1" 2>/dev/null || md5sum "$1" | cut -d' ' -f1; }

# fetch NAME URL ALGO HASH
fetch() {
  local name="$1" url="$2" algo="$3" want="$4" got
  local file="$DEST/$name"
  if [[ -f "$file" ]]; then
    got="$([[ "$algo" == md5 ]] && md5sum_ "$file" || sha256 "$file")"
    if [[ "$got" == "$want" ]]; then
      echo "✓ $name already present and verified."
      return
    fi
  fi
  echo "Downloading $name…"
  curl -L --fail --progress-bar -o "$file.part" "$url"
  got="$([[ "$algo" == md5 ]] && md5sum_ "$file.part" || sha256 "$file.part")"
  if [[ "$got" != "$want" ]]; then
    echo "Checksum mismatch for $name ($got != $want); aborting." >&2
    rm -f "$file.part"
    exit 1
  fi
  mv "$file.part" "$file"
  echo "✓ Saved $name"
}

fetch big-lama.pt \
  https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt \
  md5 e3aa4aaa15225a33ec84f9f4bc47e500
fetch realesr-animevideov3.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth \
  sha256 b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d
fetch realesr-general-x4v3.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth \
  sha256 8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292
fetch realesr-general-wdn-x4v3.pth \
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth \
  sha256 1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca

if [[ "${1:-}" != "--no-faces" ]]; then
  fetch GFPGANv1.4.pth \
    https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth \
    sha256 e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad
  fetch detection_Resnet50_Final.pth \
    https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth \
    sha256 6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d
fi
echo "All models ready in $DEST"
