"""Lung CT: does the root of a tree reach its vessel voxels inside one inference window?

pulmav.py predicts with P^3 windows at stride P/2 and averages them. For every vessel voxel of the test volumes this
script checks, window by window, whether the voxel's connected piece of its tree mask inside the window (26-neighbour
connectivity) contains a root voxel (distance transform >= 0.8 of the maximum, as in pulmav.tree_distance). Reported by
the geodesic bins of pulmav.py: the share of voxels joined to their root in at least one window and in every window.
CPU only.

  python explore3d/pulmav_windows.py --root /data/datasets/hipas --out runs/depend/pulmav_windows.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from pulmav import GEO_BINS, GEO_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/hipas")
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--out", default="runs/depend/pulmav_windows.json")
    args = ap.parse_args()
    root, P = Path(args.root), args.patch
    S = P // 2
    names = GEO_NAMES[:-1]
    tot, some, every = (np.zeros(len(names)) for _ in range(3))
    for name in json.loads((root / "split.json").read_text())["test"]:
        z = np.load(root / f"{name}.npz")
        geo = np.load(root / "geo_v1" / f"{name}.npz")
        for key in ("art", "vein"):
            mask = z[key].astype(bool)
            full = [max(P, -(-(max(s, P) - P) // S) * S + P) for s in mask.shape]
            m = np.zeros(full, bool)
            m[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = mask
            g = -np.ones(full, np.float32)
            g[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = geo[key].astype(np.float32)
            edt = ndimage.distance_transform_edt(mask)
            rootm = np.zeros(full, bool)
            rootm[:mask.shape[0], :mask.shape[1], :mask.shape[2]] = edt >= 0.8 * edt.max()
            vox = np.argwhere(g >= 0)
            b = np.digitize(g[g >= 0], GEO_BINS) - 1
            seen_some, seen_every = np.zeros(len(vox), bool), np.ones(len(vox), bool)
            for i in range(0, full[0] - P + 1, S):
                for j in range(0, full[1] - P + 1, S):
                    for k in range(0, full[2] - P + 1, S):
                        inside = ((vox >= (i, j, k)) & (vox < (i + P, j + P, k + P))).all(1)
                        if not inside.any():
                            continue
                        lab, _ = ndimage.label(m[i:i + P, j:j + P, k:k + P], structure=np.ones((3, 3, 3)))
                        roots = np.unique(lab[rootm[i:i + P, j:j + P, k:k + P]])
                        v = vox[inside] - (i, j, k)
                        ok = np.isin(lab[v[:, 0], v[:, 1], v[:, 2]], roots[roots > 0])
                        seen_some[inside] |= ok
                        seen_every[inside] &= ok
            np.add.at(tot, b, 1)
            np.add.at(some, b, seen_some)
            np.add.at(every, b, seen_every)
    out = {n: dict(n=int(t), some_window=float(s / t), every_window=float(e / t))
           for n, t, s, e in zip(names, tot, some, every)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(patch=P, stride=S, bins=out)) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
