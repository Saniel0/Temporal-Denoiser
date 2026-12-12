"""Separate fine hair from luminous lace and probe history and direct inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.controls import checked_cache
from rill.evaluate import frame_scale, predict, tensor
from rill.model import load
from rill.studies.regions import AlterHistory, blur, dilate, masks, save
from src.data.dataset import load_sequence_npz

WINDOW = slice(73, 86)


def separate(roughness, albedo):
    m = masks(16, roughness)
    colors = torch.tensor([[0.34, 0.56, 0.63], [0.57, 0.32, 0.49], [0.56, 0.36, 0.48]])
    a = torch.as_tensor(albedo).float()
    match = [(a - c).abs().amax(-1) < 0.001 for c in colors]
    hair = m["thread_lace"] & (match[0] | match[1])
    lace = m["thread_lace"] & match[2]
    if not torch.equal(hair | lace, m["thread_lace"]):
        raise ValueError("Unidentified thread or lace")
    other = m["bell"] | lace
    for v in (0.37, 0.42, 0.29):
        other |= (torch.as_tensor(roughness).float() - v).abs() < 0.0006
    clear = ~dilate(other, 3)
    return {
        "hair": hair & clear,
        "lace": lace,
        "gap": dilate(hair, 1) & ~hair & clear,
        "outer": dilate(hair, 5) & ~dilate(hair, 2) & clear,
        "bell": m["bell"],
    }


def measure(name, mode, target, first, second, zones, gates=None):
    avg = 0.5 * (first + second)
    hf = target - blur(target, 5)
    high = avg - blur(avg, 5)
    for k, m in zones.items():
        if m.sum() < 64:
            raise ValueError(k)
        yield {
            "model": name,
            "mode": mode,
            "zone": k,
            "pixels": int(m.sum()),
            "bias": float((avg - target)[m].mean()),
            "mean": float(avg[m].mean()),
            "fine": float(
                (hf[m] * high[m]).sum() / hf[m].square().sum().clamp_min(1e-6)
            ),
            "random_rms": float((0.5 * (first - second)[m].square().mean()).sqrt()),
            "retain": None if gates is None else float(gates[:, 0][m].mean()),
            "direct": None if gates is None else float(gates[:, 1][m].mean()),
        }


@torch.inference_mode()
def run(args):
    raw = load_sequence_npz(next(Path("data/test").glob("16_*.npz")), spp=1)
    seq = {
        k: (
            v[:86].copy()
            if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
            else v
        )
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    second = raw["samples_4spp"][:86, 1].astype("f4")
    del raw
    zones = separate(seq["roughness"][WINDOW], seq["albedo"][WINDOW])
    scale = frame_scale(tensor(seq["reference"][:1], "cpu"))

    def light(x):
        return torch.log1p(x.cpu() / scale).mean(1)

    target = light(tensor(seq["reference"][WINDOW], "cpu"))
    yield from measure("reference", "normal", target, target, target, zones)
    with checked_cache(next(args.cache.glob("16_*.npz"))) as data:
        for key in ("RR", "ReLAX"):
            v = light(tensor(data[key][WINDOW], "cpu"))
            for row in measure(key, "primary", target, v, v, zones):
                row["random_rms"] = None
                yield row
    for p in args.weights:
        net = load(p, "cuda", True)
        if net.extra is not None or net.config.get("tide") or net.transport is not None:
            raise ValueError("Select simple native feedback models only")
        modes = ["normal", "reset"]
        if net.dye is not None:
            modes.append("no_dye")
        for mode in modes:
            if mode == "no_dye":
                net.dye = None
            model = AlterHistory(net, mode) if mode == "reset" else net
            values = []
            traces = []
            for color in (seq["color"], second):
                collected = []

                def capture(_m, _in, out, collected=collected):
                    collected.append(out[:, 3:7, :512, :512].detach())

                hook = net.final.register_forward_hook(capture)
                try:
                    values.append(light(predict(model, dict(seq, color=color))[WINDOW]))
                finally:
                    hook.remove()
                if len(collected) != 86:
                    raise ValueError("Unexpected decoder invocation count")
                logits = torch.cat(collected[WINDOW]).float()
                retain = logits[:, :3].sigmoid().mean(1)
                if mode == "reset":
                    retain = retain * 0
                direct = (1 - retain) * logits[:, 3].sigmoid()
                traces.append(torch.stack((retain, direct), 1).cpu())
            rows = list(
                measure(
                    p.stem, mode, target, *values, zones, torch.stack(traces).mean(0)
                )
            )
            print(p.stem, mode, rows[0]["fine"], rows[0]["random_rms"], flush=True)
            yield from rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    args = p.parse_args()
    save(args.out, run(args))
