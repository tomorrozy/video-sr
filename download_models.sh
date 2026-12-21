#!/usr/bin/env bash
# 下载推理所需权重到 models/（约 175 MB）
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models/cugan

ESRGAN=https://github.com/xinntao/Real-ESRGAN/releases/download
get() { [ -f "$2" ] || curl -L --fail --retry 3 -o "$2" "$1"; }

get "$ESRGAN/v0.1.0/RealESRGAN_x4plus.pth"            models/RealESRGAN_x4plus.pth
get "$ESRGAN/v0.2.1/RealESRGAN_x2plus.pth"            models/RealESRGAN_x2plus.pth
get "$ESRGAN/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth" models/RealESRGAN_x4plus_anime_6B.pth
get "$ESRGAN/v0.2.5.0/realesr-animevideov3.pth"       models/realesr-animevideov3.pth
get "$ESRGAN/v0.2.5.0/realesr-general-x4v3.pth"       models/realesr-general-x4v3.pth
get "$ESRGAN/v0.2.5.0/realesr-general-wdn-x4v3.pth"   models/realesr-general-wdn-x4v3.pth

CUGAN=https://raw.githubusercontent.com/wuzerun-888/Real-CUGAN/master
for w in up4x-latest-conservative.pth up4x-latest-no-denoise.pth up4x-latest-denoise3x.pth; do
  get "$CUGAN/weights_v3/$w" "models/cugan/$w"
done
echo "models ready."
