#!/usr/bin/env bash
# 下载推理所需权重到 models/（约 175 MB）
# 来源：本仓库 Release v1.0.0（上游为 xinntao/Real-ESRGAN 与 bilibili/Real-CUGAN，许可见 README）
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models/cugan

REL=https://github.com/tomorrozy/video-sr/releases/download/v1.0.0
get() { [ -f "$2" ] || curl -L --fail --retry 3 -o "$2" "$1"; }

get "$REL/RealESRGAN_x4plus.pth"            models/RealESRGAN_x4plus.pth
get "$REL/RealESRGAN_x2plus.pth"            models/RealESRGAN_x2plus.pth
get "$REL/RealESRGAN_x4plus_anime_6B.pth"   models/RealESRGAN_x4plus_anime_6B.pth
get "$REL/realesr-animevideov3.pth"         models/realesr-animevideov3.pth
get "$REL/realesr-general-x4v3.pth"         models/realesr-general-x4v3.pth
get "$REL/realesr-general-wdn-x4v3.pth"     models/realesr-general-wdn-x4v3.pth

for w in up4x-latest-conservative.pth up4x-latest-no-denoise.pth up4x-latest-denoise3x.pth; do
  get "$REL/$w" "models/cugan/$w"
done
echo "models ready."
