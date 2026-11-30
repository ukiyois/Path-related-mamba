"""Cost of the remedies on one GPU: each remedy next to the layer it replaces, inside the networks of the experiments.

  2-D (city-map / corridor network, L 4, C 64, 64 x 64, batch 32): one orthant pair (roesser) vs channel groups (roesser_g2) and both pairs (roesser_o2)
      and the width control (roesser C76); Mamba2D one orthant per group (m2d_g4) vs all four (m2d_oc4); axis scans
      (roesser_b0) and 2DMamba (v2dmamba) for reference.
  3-D (HiPaS network, C 32, L 2, 96^3, batch 2): isotropic (iso) vs routed coupling (routed); b0, conv and mamba_tri
      for reference.
Training step (forward + backward, bf16 autocast) and forward-only latency: three interleaved passes over the models,
each 8 warm-up and 40 timed iterations (CUDA events), median of the 120; peak memory of each. Run it alone on the card.

  python explore3d/bench_fix.py --out runs/bench/fix.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch

CASES = [("2d", "roesser", 64), ("2d", "roesser_g2", 64), ("2d", "roesser_o2", 64), ("2d", "roesser", 76), ("2d", "roesser_b0", 64),
         ("2d", "m2d_g4", 64), ("2d", "m2d_oc4", 64), ("2d", "v2dmamba", 64),
         ("3d", "iso", 32), ("3d", "routed", 32), ("3d", "b0", 32), ("3d", "conv", 32), ("3d", "mamba_tri", 32)]


def make(task, kind, C, dev):
    if task == "2d":
        from corridor import build
        net = build(kind, C, 4, 64).to(dev)
        x = torch.randn(32, 2, 64, 64, device=dev)
    else:
        from vessel3d import VesselNet
        net = VesselNet(kind, C, 2, out=2).to(dev)
        x = torch.randn(2, 1, 96, 96, 96, device=dev)
    return net, x


def timed(fn, n):
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out", default="runs/bench/fix.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    nets = {}
    for task, kind, C in CASES:
        net, x = make(task, kind, C, dev)
        nets[(task, kind, C)] = (net, x, sum(p.numel() for p in net.parameters()))
    for net, x, _ in nets.values():                 # untimed pass first: cuDNN autotuning stays out of every peak
        net.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = net(x)
        y.float().mean().backward()
        net.zero_grad(set_to_none=True)
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            net(x)
    torch.cuda.synchronize()
    train_ms = {k: [] for k in nets}
    infer_ms = {k: [] for k in nets}
    peak = {k: [0, 0] for k in nets}
    for _ in range(args.passes):
        for k, (net, x, _) in nets.items():
            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(x)
                y.float().mean().backward()
                net.zero_grad(set_to_none=True)

            def infer():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    net(x)
            net.train()
            torch.cuda.reset_peak_memory_stats()
            timed(step, args.warmup)
            train_ms[k] += timed(step, args.iters)
            peak[k][0] = max(peak[k][0], torch.cuda.max_memory_allocated())
            net.eval()
            torch.cuda.reset_peak_memory_stats()
            timed(infer, args.warmup)
            infer_ms[k] += timed(infer, args.iters)
            peak[k][1] = max(peak[k][1], torch.cuda.max_memory_allocated())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    for k, (_, x, n) in nets.items():
        r = dict(task=k[0], kind=k[1], C=k[2], params_k=n / 1e3, input=list(x.shape), gpu=gpu,
                 train_ms=float(np.median(train_ms[k])), infer_ms=float(np.median(infer_ms[k])),
                 train_peak_mib=peak[k][0] / 2 ** 20, infer_peak_mib=peak[k][1] / 2 ** 20,
                 timed=len(train_ms[k]))
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"{k[0]} {k[1]:11s} C{k[2]:<3d} {n / 1e3:7.1f}k  train {r['train_ms']:8.2f} ms  infer {r['infer_ms']:8.2f} ms  "
              f"peak {r['train_peak_mib']:7.0f} / {r['infer_peak_mib']:6.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
