import argparse

import cv2
import numpy as np


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k, s = (11, 11), 1.5
    mu1 = cv2.GaussianBlur(a, k, s)
    mu2 = cv2.GaussianBlur(b, k, s)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = cv2.GaussianBlur(a * a, k, s) - mu1_sq
    s2 = cv2.GaussianBlur(b * b, k, s) - mu2_sq
    s12 = cv2.GaussianBlur(a * b, k, s) - mu1_mu2
    m = ((2 * mu1_mu2 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return float(m.mean())


def luma(frame_bgr):
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def fit_to_ref(frame, ref_w, ref_h):
    h, w = frame.shape[:2]
    if (w, h) == (ref_w, ref_h):
        return frame
    interp = cv2.INTER_AREA if (w > ref_w or h > ref_h) else cv2.INTER_CUBIC
    return cv2.resize(frame, (ref_w, ref_h), interpolation=interp)


def read_indices(path, wanted):
    """Sequentially decode video, return {idx: frame} for wanted indices."""
    cap = cv2.VideoCapture(path)
    got = {}
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in wanted:
            ok2, f = cap.retrieve()
            if ok2:
                got[i] = f
        i += 1
    cap.release()
    return got


def frame_count(path):
    cap = cv2.VideoCapture(path)
    c = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", action="append", required=True, help="name=path")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--crops", default="", help="output png path for side-by-side crops")
    ap.add_argument("--crop-frame", type=int, default=-1)
    ap.add_argument("--crop-box", default="0.35,0.30,0.65,0.60")
    ap.add_argument("--panel", type=int, default=360)
    args = ap.parse_args()

    cands = []
    for item in args.cand:
        name, path = item.split("=", 1)
        cands.append((name, path))

    ref_cap = cv2.VideoCapture(args.ref)
    ref_w = int(ref_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ref_h = int(ref_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ref_n = int(ref_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref_cap.release()

    usable = ref_n
    for name, path in cands:
        n = frame_count(path)
        if n > 0:
            usable = min(usable, n)
    if args.max_frames:
        usable = min(usable, args.max_frames)
    idxs = sorted(set(np.linspace(0, max(usable - 1, 0), num=min(args.samples, usable)).astype(int).tolist()))
    wanted = set(idxs)
    crop_idx = args.crop_frame if args.crop_frame >= 0 else idxs[len(idxs) // 2]
    wanted.add(crop_idx)

    ref_frames = read_indices(args.ref, wanted)
    results = {name: {"psnr": [], "ssim": []} for name, _ in cands}
    crops = {}
    for name, path in cands:
        got = read_indices(path, wanted)
        for i in idxs:
            if i not in got or i not in ref_frames:
                continue
            ff = fit_to_ref(got[i], ref_w, ref_h)
            results[name]["psnr"].append(psnr(luma(ff), luma(ref_frames[i])))
            results[name]["ssim"].append(ssim(luma(ff), luma(ref_frames[i])))
        if crop_idx in got:
            crops[name] = got[crop_idx]

    print(f"ref={args.ref} {ref_w}x{ref_h} usable_frames={usable} sampled={len(idxs)}")
    print(f"{'name':<18}{'PSNR(dB)':>10}{'SSIM':>10}")
    for name, _ in cands:
        r = results[name]
        if not r["psnr"]:
            print(f"{name:<18}{'n/a':>10}{'n/a':>10}")
            continue
        print(f"{name:<18}{np.mean(r['psnr']):>10.3f}{np.mean(r['ssim']):>10.4f}")

    if args.crops and crops:
        ref_f = ref_frames[crop_idx]
        x0, y0, x1, y1 = (float(v) for v in args.crop_box.split(","))
        panels = []
        all_items = [("ref720", ref_f)] + [(n, crops[n]) for n in crops]
        for name, f in all_items:
            h, w = f.shape[:2]
            cx0, cy0, cx1, cy1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
            c = f[cy0:cy1, cx0:cx1]
            scale = args.panel / c.shape[1]
            c = cv2.resize(c, (args.panel, int(round(c.shape[0] * scale))),
                           interpolation=cv2.INTER_NEAREST if c.shape[1] < args.panel else cv2.INTER_AREA)
            c = cv2.copyMakeBorder(c, 28, 2, 2, 2, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(c, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(c)
        mh = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, mh - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for p in panels]
        cv2.imwrite(args.crops, np.hstack(panels))
        print("crops ->", args.crops, "frame", crop_idx)


if __name__ == "__main__":
    main()
