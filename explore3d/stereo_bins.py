"""SceneFlow errors by surface slant and image texture: where the stereo corollary places the effect of the coupling
(evidence has to move across disparity levels on slanted surfaces, and textureless regions get none of their own).

The 400 evaluation pairs of sceneflow.py (the first 400 TEST pairs at full resolution, valid 0 < d < 192). Every valid
pixel gets
  slant    |grad d| of the ground-truth disparity (central differences, disparity px per image px); pixels whose
           neighbours are invalid or with |grad d| >= 1 (depth edges) form the bin "edge";
  texture  the standard deviation of the grey value of the left image in a 9 x 9 window, split into terciles over
           all valid pixels of the 400 pairs.
EPE and bad-1 (error > 1 px) per slant bin x texture tercile, for every checkpoint that reached its last step.

  python explore3d/stereo_bins.py --ckpts runs/e6 --out runs/depend/stereo_bins.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch
import torch.nn.functional as F
from experiment import load_checkpoint, model_state, legacy_checkpoint, load_model_state

from sceneflow import SceneFlow

SLANT_EDGES = (0.0, 0.03, 0.1, 0.3, 1.0)           # bins [0, .03) [.03, .1) [.1, .3) [.3, 1); edge = rest
SLANT_NAMES = ("0-0.03", "0.03-0.1", "0.1-0.3", "0.3-1", "edge")
TEX_NAMES = ("low", "mid", "high")


def slant_texture(L, D, max_disp):
    """(slant bin, texture value) per pixel; slant bin -1 where the pixel is invalid."""
    valid = (D > 0) & (D < max_disp)
    gx = torch.full_like(D, float("inf"))
    gy = torch.full_like(D, float("inf"))
    vx = valid[:, 2:] & valid[:, :-2]
    vy = valid[2:] & valid[:-2]
    gx[:, 1:-1] = torch.where(vx, (D[:, 2:] - D[:, :-2]) / 2, float("inf"))
    gy[1:-1] = torch.where(vy, (D[2:] - D[:-2]) / 2, float("inf"))
    slant = torch.sqrt(gx ** 2 + gy ** 2)
    b = torch.bucketize(slant, torch.tensor(SLANT_EDGES[1:], device=D.device), right=True)
    b = torch.where(torch.isfinite(slant), b, torch.full_like(b, len(SLANT_NAMES) - 1))
    b = torch.where(valid, b, torch.full_like(b, -1))
    grey = (0.299 * L[0] + 0.587 * L[1] + 0.114 * L[2])[None, None]
    m = F.avg_pool2d(grey, 9, 1, 4, count_include_pad=False)
    m2 = F.avg_pool2d(grey ** 2, 9, 1, 4, count_include_pad=False)
    tex = (m2 - m ** 2).clamp_min(0).sqrt()[0, 0]
    return b, tex


def build(path, dev):
    from flying_planes import StereoNet
    ck = load_checkpoint(path)
    name = path.stem
    config = ck.get("config", {})
    kind = config.get("model") or re.match(r"(hourglass|routed|iso_ab|iso|roesser_b0|roesser_oh|mamba_tri|conv)", name).group(1)
    C = config.get("C", int(re.search(r"_C(\d+)", name).group(1)) if "_C" in name else 32)
    net = StereoNet(kind, config.get("max_disp", 192), C, config.get("L", 4), 256, 512,
                    legacy=legacy_checkpoint(ck))
    # runs trained with --ckpt wrap the body for gradient checkpointing (sceneflow.py: body.seq); same weights
    load_model_state(net, model_state(ck))
    return net.to(dev).eval(), ck.get("it", 0), kind, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--max_disp", type=int, default=192)
    ap.add_argument("--out", default="runs/depend/stereo_bins.jsonl")
    ap.add_argument("--only", default=None, help="score only checkpoints whose name matches this regex")
    args = ap.parse_args()
    dev = "cuda"
    test = SceneFlow("TEST", train=False)
    n = min(args.n_test, len(test))
    rng = np.random.default_rng(0)
    sample = []                                                 # texture terciles from a pixel sample of all pairs
    for i in range(n):
        L, _, D = test[i]
        b, tex = slant_texture(L.to(dev), D.to(dev), args.max_disp)
        t = tex[b >= 0].cpu().numpy()
        sample.append(rng.choice(t, min(len(t), 20000), replace=False))
    q = np.quantile(np.concatenate(sample), [1 / 3, 2 / 3])
    print("texture terciles", q, flush=True)
    paths = sorted(p for d in args.ckpts for p in Path(d).glob("*.pt"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["name"] for l in open(args.out)} if Path(args.out).exists() else set()
    for p in paths:
        if p.stem in done or (args.only and not re.fullmatch(args.only, p.stem)):   # scored earlier / not asked for
            continue
        try:
            net, it, kind, C = build(p, dev)
        except RuntimeError as e:                               # checkpoints of an earlier StereoNet layout
            print(p.stem, "skipped:", str(e).splitlines()[0], flush=True)
            continue
        if net.D * 4 != args.max_disp:
            raise ValueError(f"{p} disparity range disagrees with --max_disp {args.max_disp}")
        if it < int(re.search(r"_s(\d+)", p.stem).group(1)):
            print(p.stem, "skipped: stopped at", it, flush=True)
            continue
        S, T = len(SLANT_NAMES), len(TEX_NAMES)
        err_sum, bad, cnt = np.zeros((S, T)), np.zeros((S, T)), np.zeros((S, T))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(n):
                L, R, D = test[i]
                L, R, D = L[None].to(dev), R[None].to(dev), D.to(dev)
                H, W = L.shape[-2:]
                ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
                pred = net(F.pad(L, (0, pw, ph, 0), mode="replicate"),
                           F.pad(R, (0, pw, ph, 0), mode="replicate")).float()[0, ph:, :W]
                b, tex = slant_texture(L[0], D, args.max_disp)
                tb = torch.bucketize(tex, torch.tensor(q, device=dev, dtype=tex.dtype))
                err = (pred - D).abs()
                ok = b >= 0
                cell = (b[ok] * T + tb[ok]).cpu().numpy()
                e = err[ok].cpu().numpy()
                np.add.at(err_sum.reshape(-1), cell, e)
                np.add.at(bad.reshape(-1), cell, e > 1)
                np.add.at(cnt.reshape(-1), cell, 1)
        cells = {f"{s}|{t}": dict(n=int(cnt[a, c]), epe=float(err_sum[a, c] / max(cnt[a, c], 1)),
                                  bad1=float(bad[a, c] / max(cnt[a, c], 1)))
                 for a, s in enumerate(SLANT_NAMES) for c, t in enumerate(TEX_NAMES)}
        slant = {s: dict(n=int(cnt[a].sum()), epe=float(err_sum[a].sum() / max(cnt[a].sum(), 1)),
                         bad1=float(bad[a].sum() / max(cnt[a].sum(), 1))) for a, s in enumerate(SLANT_NAMES)}
        r = dict(name=p.stem, kind=kind, C=C, it=it, pairs=n, texture_terciles=q.tolist(),
                 epe=float(err_sum.sum() / cnt.sum()), bad1=float(bad.sum() / cnt.sum()), by_slant=slant, cells=cells)
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(p.stem, "EPE %.3f" % r["epe"], "by slant", " ".join(f"{s}:{v['epe']:.2f}" for s, v in slant.items()), flush=True)


if __name__ == "__main__":
    main()
