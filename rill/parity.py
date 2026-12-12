"""Hash RGB and complete recurrent state before and after model refactors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from rill.model import load


@torch.inference_mode()
def signature(net, device):
    gen = torch.Generator().manual_seed(243)

    def rand(c):
        return torch.rand(1, c, 65, 91, generator=gen).to(device)

    def digest(x):
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite inference")
        return hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest()

    result = []
    history = None
    for i in range(3):
        color = rand(3) ** 5 * 7
        albedo = rand(3)
        normal = rand(3) * 2 - 1
        depth = rand(1) * 12
        rough = rand(1)
        flow = (rand(2) - 0.5) * (0, 1.7, 18)[i]
        if history is None:
            history = net.empty_state(color)
        rgb, history = net(color, albedo, normal, depth, rough, flow, history)
        result.append([digest(rgb), digest(history)])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--release", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.release:
        root = Path("results/weights/rill")
        names = list(json.loads((root / "selection.json").read_text()))
    else:
        root = Path("rill/work")
        with Path("rill/results/by_budget.csv").open() as f:
            names = [
                r["model"]
                for r in csv.DictReader(f)
                if r["model"] not in ("RR", "ReLAX")
            ]
    results = {}
    for name in names:
        net = load(root / (name + ".pt"), args.device, half=args.device == "cuda")
        results[name] = signature(net, args.device)
    if args.record:
        with args.file.open("x") as f:
            json.dump(results, f)
    else:
        expected = json.loads(args.file.read_text())
        diff = [
            k
            for k in expected.keys() | results.keys()
            if expected.get(k) != results.get(k)
        ]
        if diff:
            raise ValueError(f"Different RGB or history in {diff}")
    print(args.device, len(results), "models", len(results) * 3, "frames and states")
