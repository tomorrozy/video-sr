#!/usr/bin/env bash
# 下载推理所需权重到 models/（约 175 MB）
# 优先从本仓库 Release v1.0.0 下载，失败则回退到上游官方地址
# 上游：xinntao/Real-ESRGAN（BSD-3-Clause）与 bilibili/Real-CUGAN（MIT，镜像 wuzerun-888/Real-CUGAN）
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p models/cugan

REL=https://github.com/tomorrozy/video-sr/releases/download/v1.0.0
ESRGAN=https://github.com/xinntao/Real-ESRGAN/releases/download
CUGAN=https://raw.githubusercontent.com/wuzerun-888/Real-CUGAN/master/weights_v3

fetch() {
  local out=$1; shift
  [ -f "$out" ] && { echo "skip $out"; return 0; }
  for url in "$@"; do
    if curl -L --fail --retry 5 --retry-delay 3 --connect-timeout 20 -o "$out" "$url"; then
      echo "ok   $out"; return 0
    fi
    rm -f "$out"
    echo "fail $url"
  done
  echo "ERROR: cannot download $out" >&2; return 1
}

fetch models/RealESRGAN_x4plus.pth          "$REL/RealESRGAN_x4plus.pth"          "$ESRGAN/v0.1.0/RealESRGAN_x4plus.pth"
fetch models/RealESRGAN_x2plus.pth          "$REL/RealESRGAN_x2plus.pth"          "$ESRGAN/v0.2.1/RealESRGAN_x2plus.pth"
fetch models/RealESRGAN_x4plus_anime_6B.pth "$REL/RealESRGAN_x4plus_anime_6B.pth" "$ESRGAN/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
fetch models/realesr-animevideov3.pth       "$REL/realesr-animevideov3.pth"       "$ESRGAN/v0.2.5.0/realesr-animevideov3.pth"
fetch models/realesr-general-x4v3.pth       "$REL/realesr-general-x4v3.pth"       "$ESRGAN/v0.2.5.0/realesr-general-x4v3.pth"
fetch models/realesr-general-wdn-x4v3.pth   "$REL/realesr-general-wdn-x4v3.pth"   "$ESRGAN/v0.2.5.0/realesr-general-wdn-x4v3.pth"

for w in up4x-latest-conservative.pth up4x-latest-no-denoise.pth up4x-latest-denoise3x.pth; do
  fetch "models/cugan/$w" "$REL/$w" "$CUGAN/$w"
done
echo "models ready."
