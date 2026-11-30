"""Source-specific recall of trained flow-trace networks (explore3d/flowtrace.py checkpoints; inference only).

A route cell far downstream usually lies on a large river, which a network can mark without knowing the source, so
plain recall overstates how far a network traces. For each test source s and each cell c of its route, compare the
prediction for c given s ("on") with the predictions for c given the other sources of the same tile whose routes do
not pass through c ("off"). The source-specific recall on - off is what the network carried from the source.
Read by the link distance from the source for each family (axis, pair A, pair B, orthants), and on the cells that are
short in one orthant pair and long in the other (as in flowtrace.py).

  python explore3d/flowtrace_specific.py --ckpts runs/flowtrace/*.pt --out runs/flowtrace
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d"), str(ROOT / "explore3d" / "data")]

import numpy as np
import torch

from experiment import load_checkpoint, model_state, legacy_checkpoint, load_model_state

from catchment import load
from corridor import build
from depend_catchment import COMPAT, FAMS, NSTATE
from flowtrace import BIN_NAMES, BINS, make_batch, path_links, sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default="/data/datasets/catchment")
    ap.add_argument("--regions", default="eu,af,as,na,sa,au")
    ap.add_argument("--out", default="runs/flowtrace")
    args = ap.parse_args()
    dev = "cuda"
    _, _, test = load(args.data, args.regions.split(","))
    n = test["dem"].shape[-1]
    pairs = sources(test, np.random.default_rng(2), 4)          # the test sources of flowtrace.py
    by_tile = {}
    for t, s in pairs:
        by_tile.setdefault(t, []).append(s)
    tiles = [t for t, ss in by_tile.items() if len(ss) >= 2]
    groups = [tiles[i:i + 8] for i in range(0, len(tiles), 8)]
    for ck in args.ckpts:
        stem = Path(ck).stem
        model = stem.split("_L")[0].replace("flowtrace_", "")
        L = int(stem.split("_L")[1].split("_")[0])
        C = int(stem.split("_C")[1].split("_")[0])
        sd = load_checkpoint(ck)
        net = build(model, C, L, n, in_ch=2, out_ch=1, legacy=legacy_checkpoint(sd))
        net[0] = torch.nn.Conv2d(2, C, 3, padding=1)
        load_model_state(net, model_state(sd))
        net = net.to(dev).eval()
        on = np.zeros((len(FAMS), len(BINS))); off = np.zeros_like(on); cnt = np.zeros_like(on)
        b_on, b_off, b_n = np.zeros(2), np.zeros(2), np.zeros(2)     # pair-A blind, pair-B blind
        with torch.no_grad():
            for g in groups:
                tt = [t for t in g for _ in by_tile[t]]
                ss = [s for t in g for s in by_tile[t]]
                x, _, paths = make_batch(test, np.array(tt), np.array(ss))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = (net(torch.from_numpy(x).to(dev))[:, 0].float() > 0).cpu().numpy().reshape(len(ss), -1)
                k0 = 0
                for t in g:
                    m = len(by_tile[t])
                    P = pred[k0:k0 + m]
                    R = [set(p.tolist()) for p in paths[k0:k0 + m]]
                    for i in range(m):
                        path = paths[k0 + i]
                        cells = path[1:]
                        others = [j for j in range(m) if j != i]
                        # mean prediction for each cell over the other sources whose routes avoid it
                        offv = np.full(len(cells), np.nan)
                        acc = np.zeros(len(cells)); num = np.zeros(len(cells))
                        for j in others:
                            avoid = np.array([c not in R[j] for c in cells])
                            acc += avoid * P[j, cells]; num += avoid
                        ok = num > 0
                        offv[ok] = acc[ok] / num[ok]
                        onv = P[i, cells].astype(np.float64)
                        links = path_links(path, n, COMPAT, NSTATE)[:, 1:]
                        for f in range(len(FAMS)):
                            bi = np.searchsorted(BINS, links[f][ok], side="right") - 1
                            on[f] += np.bincount(bi, weights=onv[ok], minlength=len(BINS))
                            off[f] += np.bincount(bi, weights=offv[ok], minlength=len(BINS))
                            cnt[f] += np.bincount(bi, minlength=len(BINS))
                        a, bb = links[1][ok], links[2][ok]
                        for r, sel in enumerate(((bb <= 4) & (a >= 9), (a <= 4) & (bb >= 9))):
                            b_on[r] += onv[ok][sel].sum(); b_off[r] += offv[ok][sel].sum(); b_n[r] += sel.sum()
                    k0 += m
        rec = dict(ckpt=stem, model=model, L=L, C=C, tiles=len(tiles),
                   by_link={f: {BIN_NAMES[j]: dict(n=int(cnt[i, j]), on=float(on[i, j] / max(cnt[i, j], 1)),
                                                   off=float(off[i, j] / max(cnt[i, j], 1)),
                                                   specific=float((on[i, j] - off[i, j]) / max(cnt[i, j], 1)))
                                for j in range(len(BINS)) if cnt[i, j]} for i, f in enumerate(FAMS)},
                   blind={name: dict(n=int(b_n[r]), on=float(b_on[r] / max(b_n[r], 1)), off=float(b_off[r] / max(b_n[r], 1)),
                                     specific=float((b_on[r] - b_off[r]) / max(b_n[r], 1)))
                          for r, name in enumerate(("pairA_blind", "pairB_blind"))})
        print(json.dumps(rec), flush=True)
        with open(Path(args.out) / "flowtrace_specific.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
