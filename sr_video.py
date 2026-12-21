import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from arch import RRDBNet, SRVGGNetCompact

MODEL_SPECS = {
    # name: (weights file, arch, scale, arch arg: num_block for rrdb / num_conv for srvgg)
    "anime_6b": ("RealESRGAN_x4plus_anime_6B.pth", "rrdb", 4, 6),
    "animevideo_v3": ("realesr-animevideov3.pth", "srvgg", 4, 16),
    "x4plus": ("RealESRGAN_x4plus.pth", "rrdb", 4, 23),
    "x2plus": ("RealESRGAN_x2plus.pth", "rrdb", 2, 23),
    "general_x4v3": ("realesr-general-x4v3.pth", "srvgg", 4, 32),
    "cugan_conservative": ("cugan/up4x-latest-conservative.pth", "cugan", 4, 0),
    "cugan_nodenoise": ("cugan/up4x-latest-no-denoise.pth", "cugan", 4, 0),
    "cugan_denoise3x": ("cugan/up4x-latest-denoise3x.pth", "cugan", 4, 0),
}

# dihedral transforms (rot90 k turns, then optional horizontal flip)
TTA_OPS = {
    0: [(0, False)],
    2: [(0, False), (0, True)],
    4: [(0, False), (0, True), (2, False), (2, True)],
    8: [(k, f) for k in range(4) for f in (False, True)],
}


def _load_sd(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("params_ema", ckpt.get("params", ckpt))


def build_model(kind, weights_dir, denoise=1.0, device="cpu", half=False):
    fname, arch, scale, arg = MODEL_SPECS[kind]
    path = os.path.join(weights_dir, fname)
    if arch == "cugan":
        cugan_dir = os.path.join(weights_dir, "cugan")
        if cugan_dir not in sys.path:
            sys.path.insert(0, cugan_dir)
        from upcunet_v3 import RealWaifuUpScaler
        return RealWaifuUpScaler(scale, path, half, device), scale
    sd = _load_sd(path)
    if kind == "general_x4v3" and denoise < 1.0:
        wdn = _load_sd(os.path.join(weights_dir, "realesr-general-wdn-x4v3.pth"))
        sd = {k: denoise * v + (1.0 - denoise) * wdn[k] for k, v in sd.items()}
    if arch == "rrdb":
        model = RRDBNet(3, 3, scale, 64, arg, 32)
    else:
        model = SRVGGNetCompact(3, 3, 64, arg, scale)
    model.load_state_dict(sd, strict=True)
    model = model.eval().to(device)
    if half:
        model = model.half()
    return model, scale


def probe(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-of", "json", path,
    ]
    info = json.loads(subprocess.check_output(cmd).decode("utf-8", "ignore"))
    s = info["streams"][0]
    fps = s.get("avg_frame_rate") or s.get("r_frame_rate") or "24/1"
    if fps in ("0/0", ""):
        fps = s.get("r_frame_rate", "24/1")
    return int(s["width"]), int(s["height"]), fps, s.get("duration")


def _infer_core(model, x, tile, pad, scale):
    _, _, h, w = x.shape
    with torch.inference_mode():
        if tile <= 0:
            return model(x).float().clamp(0.0, 1.0)
        out = torch.empty((1, 3, h * scale, w * scale), device=x.device, dtype=torch.float32)
        for y0 in range(0, h, tile):
            y1 = min(y0 + tile, h)
            iy0, iy1 = max(y0 - pad, 0), min(y1 + pad, h)
            for x0 in range(0, w, tile):
                x1 = min(x0 + tile, w)
                ix0, ix1 = max(x0 - pad, 0), min(x1 + pad, w)
                res = model(x[:, :, iy0:iy1, ix0:ix1]).float()
                oy, ox = (y0 - iy0) * scale, (x0 - ix0) * scale
                out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                    res[:, :, oy:oy + (y1 - y0) * scale, ox:ox + (x1 - x0) * scale]
        out.clamp_(0.0, 1.0)
        return out


def infer_frame(model, frame, tile, pad, scale, device, half, tta=0):
    x = torch.from_numpy(np.ascontiguousarray(frame)).to(device, non_blocking=True)
    x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
    if half:
        x = x.half()
    ops = TTA_OPS[tta]
    acc = None
    for k, flip in ops:
        xt = torch.rot90(x, k, (2, 3)) if k else x
        if flip:
            xt = torch.flip(xt, (3,))
        y = _infer_core(model, xt, tile, pad, scale)
        if flip:
            y = torch.flip(y, (3,))
        if k:
            y = torch.rot90(y, -k, (2, 3))
        acc = y if acc is None else acc + y
    acc = (acc / len(ops)).clamp(0.0, 1.0).mul(255.0).round()
    return acc[0].permute(1, 2, 0).to(torch.uint8).cpu().numpy()


def infer_cugan(scaler, frame, tile_mode, tta=0):
    ops = TTA_OPS[tta]
    acc = None
    for k, flip in ops:
        f = np.rot90(frame, k) if k else frame
        if flip:
            f = f[:, ::-1]
        y = scaler(np.ascontiguousarray(f), tile_mode).astype(np.float32)
        if flip:
            y = y[:, ::-1]
        if k:
            y = np.rot90(y, -k)
        acc = y if acc is None else acc + y
    return np.clip(np.round(acc / len(ops)), 0, 255).astype(np.uint8)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Anime video super-resolution (tiled, fp16)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="anime_6b", choices=list(MODEL_SPECS))
    ap.add_argument("--weights-dir", default=os.path.join(here, "models"))
    ap.add_argument("--tile", type=int, default=256, help="0 = full frame")
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--denoise", type=float, default=1.0,
                    help="general_x4v3 only: 1.0 = original model, lower = blend toward denoise (wdn) model")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds, 0 = to end")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--audio", default="", help="optional audio file to mux in")
    ap.add_argument("--codec", default="libx264", choices=["libx264", "h264_nvenc", "hevc_nvenc"])
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--tta", type=int, default=0, choices=[0, 2, 4, 8],
                    help="test-time augmentation: number of dihedral views averaged (0=off)")
    ap.add_argument("--tile-mode", type=int, default=2, choices=[0, 1, 2, 3, 4],
                    help="cugan models only: internal tile mode (0=full frame, higher = less VRAM)")
    args = ap.parse_args()

    if not torch.cuda.is_available() and not args.fp32:
        sys.exit("CUDA 不可用；请安装 CUDA 版 torch，或加 --fp32 用 CPU 跑小样本。")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half = device.type == "cuda" and not args.fp32
    torch.backends.cudnn.benchmark = True

    w, h, fps, _ = probe(args.input)
    is_cugan = MODEL_SPECS[args.model][1] == "cugan"
    model, scale = build_model(args.model, args.weights_dir, args.denoise, device, half)

    dec_cmd = ["ffmpeg", "-v", "error"]
    if args.start > 0:
        dec_cmd += ["-ss", str(args.start)]
    dec_cmd += ["-i", args.input]
    if args.duration > 0:
        dec_cmd += ["-t", str(args.duration)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]

    ow, oh = w * scale, h * scale
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}", "-r", fps, "-i", "-",
    ]
    if args.audio:
        enc_cmd += ["-i", args.audio, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    enc_cmd += ["-c:v", args.codec]
    if args.codec == "libx264":
        enc_cmd += ["-preset", "slow", "-crf", str(args.crf)]
    else:
        enc_cmd += ["-preset", "p5", "-cq", str(args.crf), "-b:v", "0"]
    enc_cmd += ["-pix_fmt", "yuv420p", args.output]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    frame_bytes = w * h * 3
    n = 0
    infer_time = 0.0
    t0 = time.time()
    last = t0
    print(f"[sr] {args.model} {w}x{h} -> {ow}x{oh} @ {fps} fps, tile={args.tile} pad={args.pad} half={half} tta={args.tta}", flush=True)
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        ti = time.time()
        if is_cugan:
            out = infer_cugan(model, frame, args.tile_mode, args.tta)
        else:
            out = infer_frame(model, frame, args.tile, args.pad, scale, device, half, args.tta)
        infer_time += time.time() - ti
        enc.stdin.write(out.tobytes())
        n += 1
        if args.max_frames and n >= args.max_frames:
            break
        if time.time() - last > 5.0:
            last = time.time()
            print(f"[sr] frames={n} elapsed={time.time()-t0:.1f}s infer_fps={n/max(infer_time,1e-9):.2f}", flush=True)

    if args.max_frames and n >= args.max_frames:
        dec.terminate()
    dec.stdout.close()
    enc.stdin.close()
    dec.wait()
    enc.wait()
    if enc.returncode != 0:
        sys.exit(f"encoder failed rc={enc.returncode}")
    total = time.time() - t0
    vram = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    print(f"[sr] done frames={n} total={total:.1f}s infer={infer_time:.1f}s "
          f"infer_fps={n/max(infer_time,1e-9):.2f} e2e_fps={n/max(total,1e-9):.2f} peak_vram={vram:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
