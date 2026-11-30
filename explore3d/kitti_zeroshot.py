"""SceneFlow-trained stereo networks on KITTI without fine-tuning.

KITTI 2015 training (200 pairs): D1, the official outlier rate (error above 3 px and above 5 % of the true disparity),
and EPE, on all labelled pixels (disp_occ_0) and on the non-occluded ones (disp_noc_0). KITTI 2012 training (194
pairs): the official error rate above 3 px and EPE on all (disp_occ) and non-occluded (disp_noc) pixels. Disparities
are the 16-bit PNG values / 256, 0 = no label; predictions are capped at the network's 192 px. Rates are pooled over the
pixels of the set and, as in RAFT-Stereo's evaluation, averaged over images.

  python explore3d/kitti_zeroshot.py --kitti15 realdata/kitti15/training --kitti12 realdata/kitti12/training \
      --ckpts runs/e6/routed_s20000_C64.pt ... --out runs/kitti
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from stereo_bins import build
from zeroshot import predict


def rgb(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), np.float32) / 255).permute(2, 0, 1)


def disparity(path):
    return torch.from_numpy(np.asarray(Image.open(path), np.float32) / 256)


def pairs(root, year):
    if year == 2015:
        return [(root / "image_2" / f"{i:06d}_10.png", root / "image_3" / f"{i:06d}_10.png",
                 root / "disp_occ_0" / f"{i:06d}_10.png", root / "disp_noc_0" / f"{i:06d}_10.png") for i in range(200)]
    return [(root / "colored_0" / f"{i:06d}_10.png", root / "colored_1" / f"{i:06d}_10.png",
             root / "disp_occ" / f"{i:06d}_10.png", root / "disp_noc" / f"{i:06d}_10.png") for i in range(194)]


def evaluate(net, items, year, dev):
    tot = {s: dict(n=0, out=0, abs=0.0) for s in ("all", "noc")}
    per = {s: [] for s in ("all", "noc")}
    for left, right, occ, noc in items:
        pred = predict(net, rgb(left), rgb(right), dev)
        for scope, path in (("all", occ), ("noc", noc)):
            gt = disparity(path)
            valid = gt > 0
            err = (pred - gt).abs()[valid]
            bad = (err > 3) & (err > 0.05 * gt[valid]) if year == 2015 else err > 3
            tot[scope]["n"] += int(valid.sum()); tot[scope]["out"] += int(bad.sum()); tot[scope]["abs"] += float(err.sum())
            per[scope].append((float(bad.float().mean()), float(err.mean())))
    return {s: dict(rate_pooled=t["out"] / t["n"], epe_pooled=t["abs"] / t["n"],
                    rate_image_mean=float(np.mean([p[0] for p in per[s]])),
                    epe_image_mean=float(np.mean([p[1] for p in per[s]])), pixels=t["n"])
            for s, t in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti15", type=Path, required=True)
    ap.add_argument("--kitti12", type=Path, required=True)
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/kitti"))
    args = ap.parse_args()
    dev = "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {"kitti15": (pairs(args.kitti15, 2015), 2015), "kitti12": (pairs(args.kitti12, 2012), 2012)}
    for items, _ in sets.values():
        missing = [p for row in items for p in row if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} KITTI files missing, e.g. {missing[0]}")
    for ck in args.ckpts:
        target = args.out / f"{ck.stem}.json"
        if target.exists():
            print(ck.stem, "already scored", flush=True)
            continue
        net, step, kind, width = build(ck, dev)
        if net.D * 4 != 192:
            raise ValueError(f"{ck} does not use the 192-pixel evaluation disparity range")
        if step != 20_000:
            raise ValueError(f"{ck}: stopped at step {step}")
        result = dict(checkpoint=ck.stem, mixer=kind, width=width, step=step,
                      **{name: evaluate(net, items, year, dev) for name, (items, year) in sets.items()})
        target.write_text(json.dumps(result, indent=1) + "\n")
        print(ck.stem, {n: round(100 * result[n]["all"]["rate_pooled"], 2) for n in sets}, flush=True)
        del net


if __name__ == "__main__":
    main()
