"""Seed table for the catchment runs (explore3d/catchment.py): test IoU and recall by route link distance.

  python explore3d/summ_catchment.py <dir with catchment_*.jsonl> [more dirs]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NAMES = {"roesser_b0": "axis-aligned", "roesser": "one orthant pair", "roesser_g2": "orthants by groups", "conv": "conv"}


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))


runs = defaultdict(list)
for d in sys.argv[1:]:
    for f in sorted(Path(d).rglob("catchment_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            runs[(r["model"], r["L"], r["C"])].append(r)
for key in runs:                                         # one record per seed (the last one)
    runs[key] = list({r["seed"]: r for r in runs[key]}.values())
for L in sorted({k[1] for k in runs}):
    rows = {k: v for k, v in runs.items() if k[1] == L}
    print(f"\nL = {L}")
    for (m, _, C), rs in sorted(rows.items(), key=lambda kv: -np.mean([r["test"]["iou"] for r in kv[1]])):
        iou = [100 * r["test"]["iou"] for r in rs]
        fp = [100 * r["test"]["fp_near"] for r in rs]
        print(f"  {NAMES.get(m, m):20s} C{C} {rs[0]['params_k']:.1f}k  IoU {np.mean(iou):.2f} +- {np.std(iou, ddof=1) if len(iou) > 1 else 0:.2f}"
              f"  (seeds {sorted(r['seed'] for r in rs)})  false positives near the outlet {np.mean(fp):.2f}%")
    best = max(rows, key=lambda k: np.mean([r["test"]["iou"] for r in rows[k]]))
    for k in rows:
        if k != best:
            print(f"  {NAMES.get(best[0])} - {NAMES.get(k[0])}: "
                  f"{np.mean([100 * r['test']['iou'] for r in rows[best]]) - np.mean([100 * r['test']['iou'] for r in rows[k]]):+.2f} IoU, "
                  f"t = {welch([r['test']['iou'] for r in rows[best]], [r['test']['iou'] for r in rows[k]]):.1f}")
    for fam in ("axis", "pair", "orthants"):
        print(f"  recall on catchment cells by route link distance ({fam} family):")
        bins = list(next(iter(rows.values()))[0]["test"]["by_link"][fam])
        print("    " + " " * 22 + "".join(f"{b:>9s}" for b in bins))
        for (m, _, C), rs in sorted(rows.items()):
            vals = [np.mean([100 * r["test"]["by_link"][fam][b]["recall"] for r in rs]) for b in bins]
            print(f"    {NAMES.get(m, m):22s}" + "".join(f"{v:9.1f}" for v in vals))
