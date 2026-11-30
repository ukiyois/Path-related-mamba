"""Pieces of real vessel paths per path family (CPU only; no network).

For every test volume of HiPaS (artery, vein) and HVM (portal, hepatic) and each of its two trees: the largest connected
component, its root (voxels at >= 0.8 of the maximal distance to the mask boundary, as in pulmav.tree_distance) and
the geodesic distance from the root. Voxels are sampled in bins of geodesic distance; for each, the geodesic path to
the root (26-connected) is split into unit steps (a diagonal step continues the previous axis first) and its pieces are
counted in three families: straight pieces (axis-aligned scans), monotone pieces of the best orthant pair (one pair),
monotone pieces of any orthant (all orthants).

  python explore3d/vessel_pieces.py --hipas D:/data_relay/stats/hipas --hvm D:/data_relay/stats/hvm --out runs/pieces
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SPACING = 1.6
BINS = [(0, 32), (32, 64), (64, 96), (96, 128), (128, 1e9)]
PAIRS = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]


def pieces(path):
    steps = [tuple(int(v) for v in b - a) for a, b in zip(path[:-1], path[1:])]
    units, prev = [], None
    for s in steps:
        ax = [i for i in range(3) if s[i]]
        if prev is not None and prev in ax:
            ax.remove(prev)
            ax = [prev] + ax
        for i in ax:
            u = [0, 0, 0]
            u[i] = s[i]
            units.append(tuple(u))
            prev = i

    def count(ok):
        k, cur = 1, []
        for u in units:
            if cur and not ok(cur + [u]):
                k, cur = k + 1, []
            cur.append(u)
        return k

    axis = count(lambda c: len(set(c)) == 1)
    mono = count(lambda c: all(len({np.sign(u[i]) for u in c if u[i]}) <= 1 for i in range(3)))
    pair = min(count(lambda c, sg=sg: any(all(t[i] * u[i] >= 0 for u in c for i in range(3))
                                          for t in (sg, tuple(-x for x in sg)))) for sg in PAIRS)
    return len(units), axis, pair, mono


def one(job):
    from scipy import ndimage
    from skimage.graph import MCP_Geometric
    data, name, key, tree, per_bin = job
    z = np.load(Path(data) / f"{name}.npz")
    m = z[key].astype(bool)
    lab, _ = ndimage.label(m, structure=np.ones((3, 3, 3)))
    if lab.max() == 0:
        return []
    big = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    edt = ndimage.distance_transform_edt(big)
    root = np.argwhere(edt >= 0.8 * edt.max())
    mcp = MCP_Geometric(np.where(big, 1.0, np.inf), fully_connected=True)
    d, _ = mcp.find_costs(root)
    d = np.where(big & np.isfinite(d), d * SPACING, -1)
    rng = np.random.default_rng(abs(hash((name, key))) % 2 ** 32)
    out = []
    for lo, hi in BINS:
        cand = np.argwhere((d >= lo) & (d < hi))
        if not len(cand):
            continue
        for c in cand[rng.choice(len(cand), size=min(per_bin, len(cand)), replace=False)]:
            n, a, p, mo = pieces(np.array(mcp.traceback(tuple(c))))
            out.append(dict(volume=name, tree=tree, mm=float(d[tuple(c)]), steps=n, axis=a, pair=p, mono=mo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hipas", required=True)
    ap.add_argument("--hvm", required=True)
    ap.add_argument("--per_bin", type=int, default=40)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--out", default="runs/pieces")
    args = ap.parse_args()
    jobs = []
    for data, keys, trees, task in ((args.hipas, ("art", "vein"), ("artery", "vein"), "lung"),
                                    (args.hvm, ("pv", "hv"), ("portal", "hepatic"), "liver")):
        test = json.loads((Path(data) / "split.json").read_text())["test"]
        jobs += [(data, n, k, f"{task}/{t}", args.per_bin) for n in test for k, t in zip(keys, trees)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    with Pool(args.procs) as pool:
        for r in pool.imap_unordered(one, jobs):
            recs += r
    with open(out / "vessel_pieces.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    for task in ("lung", "liver"):
        rs = [r for r in recs if r["tree"].startswith(task)]
        print(task, len(rs), "paths")
        for lo, hi in BINS:
            b = [r for r in rs if lo <= r["mm"] < hi]
            if b:
                med = {k: float(np.median([r[k] for r in b])) for k in ("steps", "axis", "pair", "mono")}
                run = np.mean([r["steps"] / r["axis"] for r in b])
                print(f"  {lo:>3}-{hi if hi < 1e8 else 'inf'} mm  n={len(b):5d}  steps {med['steps']:.0f}  straight {med['axis']:.0f}"
                      f"  one pair {med['pair']:.0f}  monotone {med['mono']:.0f}  voxels per straight piece {run:.2f}")


if __name__ == "__main__":
    main()
