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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "explore3d")]

import numpy as np
import torch

from experiment import prepare_run, write_result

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
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for begin, end in events:
        begin.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [begin.elapsed_time(end) for begin, end in events]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out", default="runs/bench/fix.jsonl")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    target = Path(args.out)
    prepare_run(target.parent, target.stem, args)
    results = {key: dict(train=[], infer=[], peak=[0, 0]) for key in CASES}
    for _ in range(args.passes):
        for index, key in enumerate(CASES):
            # One live model per measurement; initialization is repeated with the same seed.
            torch.manual_seed(index)
            baseline = torch.cuda.memory_allocated()
            net, x = make(*key, dev)
            record = results[key]

            def step(net=net, x=x):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(x)
                y.float().mean().backward()
                net.zero_grad(set_to_none=True)

            def infer(net=net, x=x):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    net(x)

            for mode, fn, slot in (("train", step, 0), ("infer", infer, 1)):
                net.train(mode == "train")
                timed(fn, args.warmup)
                torch.cuda.reset_peak_memory_stats()
                record[mode] += timed(fn, args.iters)
                record["peak"][slot] = max(record["peak"][slot], torch.cuda.max_memory_allocated() - baseline)
            record["params"] = sum(p.numel() for p in net.parameters())
            record["input"] = list(x.shape)
            del step, infer, fn, net, x
    gpu = torch.cuda.get_device_name(0)
    for key, record in results.items():
        r = dict(task=key[0], kind=key[1], C=key[2], params_k=record["params"] / 1e3,
                 input=record["input"], gpu=gpu,
                 train_ms=float(np.median(record["train"])), infer_ms=float(np.median(record["infer"])),
                 train_peak_mib=record["peak"][0] / 2 ** 20, infer_peak_mib=record["peak"][1] / 2 ** 20,
                 timed=len(record["train"]))
        write_result(target, r, args)
        print(f"{key[0]} {key[1]:11s} C{key[2]:<3d} {r['params_k']:7.1f}k  "
              f"train {r['train_ms']:8.2f} ms  infer {r['infer_ms']:8.2f} ms  "
              f"peak {r['train_peak_mib']:7.0f} / {r['infer_peak_mib']:6.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
