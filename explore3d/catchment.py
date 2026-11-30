"""Catchment delineation from a raw DEM: a real task in which the answer at a cell is decided along its flow route.

Data: HydroSHEDS v1 (Lehner et al. 2008), 15 arc-second tiles prepared by explore3d/data/prep_catchment.py: the
void-filled DEM of a 128 x 128 tile (about 59 km across) and one outlet cell on a river; the target is the catchment of
the outlet, every cell whose water reaches it under the HydroSHEDS flow directions. These come from the
hydrologically conditioned DEM, so the network has to learn the routing rather than copy steepest descent: on the raw
DEM, steepest descent gives the official direction on about 62 % of the cells, and pit filling + D8 recovers the
catchment with a median IoU of about 0.78 (explore3d/data/check_catchment.py; the test reference is in report.json).

Whether a cell belongs to the catchment is decided by where its flow route ends, and the route is the only carrier:
two thirds of the cells within 8 cells of the outlet drain elsewhere. The route from a cell to the outlet has a link
distance in each path family, axis-aligned segments, monotone pieces of one orthant pair, and monotone pieces of all
four orthants, by which the results are read, as for the city maps.

Network: the single-resolution stack of the corridor experiments (corridor.build) with a 3 x 3 stem for every mixer
alike (the DEM needs neighbour differences); input: the DEM standardised per tile and the outlet; output: the
catchment logit. Loss: binary cross-entropy + soft Dice per tile; augmentation: the dihedral group.
Metrics on the test tiles, up to four outlets each: IoU of the catchment at threshold 0.5 (mean over outlets); recall on the
catchment cells by the link distance of their route for each family; false positives within 16 cells of the outlet.

  python explore3d/catchment.py --model roesser_g2 --L 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d"), str(ROOT / "explore3d" / "data")]

import numpy as np
import torch
import torch.nn.functional as F

from check_catchment import COMPAT, NSTATE, catchment, down_of, kids_csr, route_links
from corridor import build

FAMILIES = ("axis", "pair", "orthants")
LINK_BINS = [1, 3, 5, 9, 17, 33]                 # link distance (number of pieces) of the route; the last bin is open
NEAR = 16                                         # cells around the outlet where false positives are counted


def load(root, regions):
    parts = {s: dict(dem=[], dirk=[], outlets=[]) for s in range(3)}
    for region in regions:
        z = np.load(Path(root) / f"{region}.npz")
        for s in range(3):
            sel = z["split"] == s
            for k in parts[s]:
                parts[s][k].append(z[k][sel])
    return [{k: np.concatenate(v) for k, v in parts[s].items()} for s in range(3)]


def make_batch(split, tiles, outlets):
    dem = split["dem"][tiles].astype(np.float32)
    mu = dem.mean((1, 2), keepdims=True)
    sd = np.maximum(dem.std((1, 2), keepdims=True), 1.0)
    B, n = len(tiles), dem.shape[-1]
    x = np.zeros((B, 2, n, n), np.float32)
    x[:, 0] = (dem - mu) / sd
    y = np.zeros((B, n, n), np.float32)
    trees = []
    for b, (t, p) in enumerate(zip(tiles, outlets)):
        x[b, 1].flat[p] = 1.0
        start, idx = kids_csr(down_of(split["dirk"][t]))
        y[b] = catchment(start, idx, p, n * n).reshape(n, n)
        trees.append((start, idx))
    return x, y, trees


def dihedral(t, k):
    t = torch.rot90(t, k % 4, (-2, -1))
    return t.transpose(-2, -1) if k >= 4 else t


BIN_NAMES = [f"{lo}-{hi - 1}" for lo, hi in zip(LINK_BINS, LINK_BINS[1:])] + [f"{LINK_BINS[-1]}+"]


def evaluate(net, split, dev, max_outlets=4, batch=32):
    pairs = [(t, int(p)) for t in range(len(split["outlets"])) for p in split["outlets"][t][:max_outlets] if p >= 0]
    n = split["dem"].shape[-1]
    yy, xx = np.divmod(np.arange(n * n), n)
    ious, areas = [], []
    tot = np.zeros((len(FAMILIES), len(LINK_BINS)), np.int64)
    hits = np.zeros_like(tot)
    near_n = near_fp = 0
    with torch.no_grad():
        for i in range(0, len(pairs), batch):
            tiles, outs = zip(*pairs[i:i + batch])
            x, y, trees = make_batch(split, np.array(tiles), np.array(outs))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = (net(torch.from_numpy(x).to(dev))[:, 0].float() > 0).cpu().numpy()
            for b, p in enumerate(outs):
                mem, pr = y[b].astype(bool).ravel(), pred[b].ravel()
                ious.append(float((mem & pr).sum() / max((mem | pr).sum(), 1)))
                areas.append(int(mem.sum()))
                links = route_links(*trees[b], p, n, COMPAT, NSTATE)
                cells = mem.copy()
                cells[p] = False
                for f in range(len(FAMILIES)):
                    b_ = np.searchsorted(LINK_BINS, links[f][cells], side="right") - 1
                    tot[f] += np.bincount(b_, minlength=len(LINK_BINS))
                    hits[f] += np.bincount(b_, weights=pr[cells], minlength=len(LINK_BINS)).astype(np.int64)
                py, px = divmod(p, n)
                ring = (np.maximum(np.abs(yy - py), np.abs(xx - px)) <= NEAR) & ~mem
                near_n += int(ring.sum())
                near_fp += int(pr[ring].sum())
    by_link = {f: {BIN_NAMES[b]: dict(n=int(tot[i, b]), recall=float(hits[i, b] / tot[i, b]))
                   for b in range(len(LINK_BINS)) if tot[i, b]} for i, f in enumerate(FAMILIES)}
    rows = np.array([ious, areas], np.float64).T
    return dict(outlets=len(pairs), iou=float(np.mean(ious)), iou_median=float(np.median(ious)),
                fp_near=near_fp / max(near_n, 1), by_link=by_link), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/data/datasets/catchment")
    ap.add_argument("--regions", default="eu,af,as,na,sa,au")
    ap.add_argument("--out", default="runs/catchment")
    args = ap.parse_args()
    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"catchment_{args.model}_L{args.L}_C{args.C}" + (f"_seed{args.seed}" if args.seed else "")
    train, val, test = load(args.data, args.regions.split(","))
    n = train["dem"].shape[-1]
    torch.manual_seed(args.seed)
    net = build(args.model, args.C, args.L, n, in_ch=2, out_ch=1)
    net[0] = torch.nn.Conv2d(2, args.C, 3, padding=1)
    net = net.to(dev)
    nparam = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(args.seed)
    ck_path = out / f"{name}.pt"
    log = open(out / f"{name}.log", "a")
    print(f"{name}: {nparam / 1e3:.1f}k params, {len(train['dem'])} / {len(val['dem'])} / {len(test['dem'])} tiles, "
          f"{args.steps} steps", file=log, flush=True)
    it0 = 0
    if ck_path.exists():                                              # resume after a crash
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        it0, rng = ck["it"], ck["rng"]
        print(f"resumed at it {it0}", file=log, flush=True)
    nout = (train["outlets"] >= 0).sum(1)
    t0, skipped = time.time(), 0
    for it in range(it0 + 1, args.steps + 1):
        tiles = rng.integers(0, len(nout), args.batch)
        outs = train["outlets"][tiles, (rng.random(args.batch) * nout[tiles]).astype(int)]
        x, y, _ = make_batch(train, tiles, outs)
        ks = rng.integers(0, 8, args.batch)
        x = torch.stack([dihedral(torch.from_numpy(a), k) for a, k in zip(x, ks)]).to(dev)
        y = torch.stack([dihedral(torch.from_numpy(a), k) for a, k in zip(y, ks)]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = net(x)[:, 0].float()
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum((1, 2)) + 1) / (p.sum((1, 2)) + y.sum((1, 2)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        sched.step()
        if it % 500 == 0:
            print(f"it {it} loss {loss.item():.4f} {time.time() - t0:.0f}s", file=log, flush=True)
        if it % 1000 == 0 or it == args.steps:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), it=it, rng=rng),
                       ck_path)
    net.eval()
    (v, _), (t, rows) = evaluate(net, val, dev, max_outlets=2), evaluate(net, test, dev)
    np.savez_compressed(out / f"{name}_outlets.npz", rows=rows, columns=np.array(["iou", "area"]))
    r = dict(name=name, model=args.model, L=args.L, C=args.C, params_k=nparam / 1e3, steps=args.steps,
             seconds=time.time() - t0, skipped_steps=skipped, seed=args.seed, val=v, test=t)
    print(json.dumps(r), file=log, flush=True)
    with open(out / f"{name}.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
