"""Light changes, stability and retained structure at the frozen Alley pose."""

import argparse
from pathlib import Path

import numpy as np
import torch

from rill.evaluate import predict
from rill.model import load
from rill.studies.frozen_light import POSE, SEED, N
from rill.studies.regions import blur, save
from src.baselines.dlss_rr import DLSSRayReconstruction
from src.baselines.nrd_relax import NRDRelaxDenoiser

TOP, LEFT = 384, 149
CROP = (slice(None), slice(TOP, 512), slice(LEFT, LEFT + 96))
BANDS = {"color": (-0.5, 0, 0.5), "energy": (1.0, 1.0, 1.0)}


def signal():
    v = np.zeros(N, dtype="f4")
    v[24:48] = 1.0
    v[72:] = np.where(np.arange(24) % 4 < 2, 1.0, -1.0)
    return v


def driven(seq, axis):
    x = seq["color"].copy()
    gain = np.exp2(signal()[:, None] * np.asarray(BANDS[axis], dtype="f4"))
    x[:, 352:512, 117:277, :] *= gain[:, None, None, :]
    return {**seq, "color": x}


def patches(images):
    # Average each 16x16 tile in linear HDR, then take log2 for changes in stops.
    x = images.reshape(N, 8, 16, 6, 16, 3).mean((2, 4), dtype=np.float64)
    log = np.log2(x + 1e-6)
    return {"color": log[..., 2] - log[..., 0], "energy": np.log2(x.mean(-1) + 1e-6)}


def metrics(name, first, second, ref1, ref2):
    def light(x):
        return torch.log1p(torch.as_tensor(x).float() / unit).mean(-1)

    unit = float((ref1.mean(dtype="f8") + ref2.mean(dtype="f8")) * 0.5)
    a, b = light(first)[24:], light(second)[24:]
    c, d = light(ref1[None]), light(ref2[None])

    def transfer(k):
        def band(x):
            return x - blur(x, 5) if k == 1 else blur(x, 3) - blur(x, 11)

        r, t = band(c), band(d)
        den = (r * t).mean()
        if den <= 1.0e-7:
            raise ValueError("Reference too weak")
        return float((band((a + b) * 0.5) * (r + t) * 0.5).mean() / den)

    def rms(x):
        return float(x.square().mean().sqrt())

    stack = torch.cat([a, b])
    delta = stack.view(2, N - 24, *stack.shape[1:]).diff(dim=1)
    patch = patches(first)["color"][24:] - patches(second)["color"][24:]
    return {
        "model": name,
        "fine": transfer(1),
        "medium": transfer(3),
        "seed_rms": rms((a - b) / np.sqrt(2.0)),
        "change_rms": rms(delta),
        "change_p95": float(torch.quantile(delta.abs(), 0.95)),
        "color_seed": float(np.sqrt(np.mean(patch**2) * 0.5)),
        "bias": float(stack.mean() - (c.mean() + d.mean()) * 0.5),
    }


def translated(x, offsets):
    """Rigid image-space translation. Keep every 1-spp observation unfiltered."""
    out = np.empty_like(x)
    for j, k in enumerate(offsets):
        out[j] = np.roll(x[j], int(k), axis=1)
    return out


def memory_contrast(aa, ab, ba, bb):
    """RMS factorial contrasts for old and new draws, including their interaction."""

    def rms(x):
        return np.sqrt(np.mean(np.square(x, dtype="f8"), axis=tuple(range(1, x.ndim))))

    old = rms(((aa - ba) + (ab - bb)) * 0.5)
    new = rms(((aa - ab) + (ba - bb)) * 0.5)
    joint = rms(((aa - ab) - (ba - bb)) * 0.5)
    total = old**2 + new**2 + joint**2
    return old, new, joint, old**2 / np.maximum(total, 1.0e-20)


def memory_probe(run, paths, seq, name, unit):
    """Exchange noise streams halfway through a static shot, with no reset."""
    split = N // 2
    crops = []
    for i in range(2):
        for j in range(2):
            x = np.concatenate((paths[i, :split], paths[j, split:]))
            crop = run({**seq, "color": x.astype("f4")})
            if j and not np.allclose(
                crops[-1][:split], crop[:split], rtol=1e-4, atol=2e-5
            ):
                raise ValueError(f"{name} suffix affected the past")
            crops.append(crop)
    rows = []
    for axis in ("pixel", "color", "energy"):
        signals = [
            np.log1p(x / unit).mean(-1) if axis == "pixel" else patches(x)[axis]
            for x in crops
        ]
        for i, (old, new, joint, share) in enumerate(zip(*memory_contrast(*signals))):
            if i >= split - 1:
                rows.append(
                    {
                        "model": name,
                        "axis": axis,
                        "common": i - split + 1,
                        "past": old,
                        "recent": new,
                        "interaction": joint,
                        "past_share": share,
                    }
                )
    return rows


def score(seq, paths, fn, name, offsets=None, memory_unit=None):
    def run(x):
        if offsets is not None:
            x = {**x, "color": translated(x["color"], offsets)}
        y = fn(x)
        if torch.is_tensor(y):
            y = y.permute(0, 2, 3, 1).cpu().numpy()
        if offsets is None:
            crop = y[CROP].astype("f4")
        else:
            crop = np.stack(
                [f[TOP:, LEFT + k : LEFT + k + 96] for f, k in zip(y, offsets)]
            ).astype("f4")
        if not np.isfinite(crop).all() or crop.min() < 0:
            raise ValueError(name)
        return crop

    if memory_unit is not None:
        return memory_probe(run, paths, seq, name, memory_unit)

    rows = []
    steady = []
    for j, path in enumerate(paths):
        s = {**seq, "color": path.astype("f4")}
        base = run(s)
        steady.append(base)
        q = patches(base)
        for axis in BANDS:
            changed = run(driven(s, axis))
            if not np.allclose(changed[:24], base[:24], rtol=1.0e-4, atol=2.0e-5):
                raise ValueError(f"{name} pre-step mismatch")
            diff = patches(changed)[axis] - q[axis]
            for i, level in enumerate(signal()):
                rows.append(
                    {
                        "model": name,
                        "stream": j,
                        "axis": axis,
                        "frame": i,
                        "input": level,
                        "response": np.mean(diff[i]),
                        "spread": np.std(diff[i]),
                    }
                )
    return rows, steady


@torch.inference_mode()
def main(args):
    with np.load(args.data) as data:
        if data["seed"] != SEED or data["pose"] != POSE:
            raise ValueError("Unexpected capture")
        seq = {
            k: np.repeat(
                data[k][None].astype("i4" if k == "instance_id" else "f4"), N, 0
            )
            for k in (
                "normal",
                "depth",
                "roughness",
                "position",
                "instance_id",
                "c2w",
                "albedo",
            )
        }
        seq["x_fov"] = float(data["x_fov"])
        seq["motion_vectors"] = np.zeros((N, 512, 512, 2), "f4")
        paths = data["rays"]
        if args.warm:
            if not args.memory:
                raise ValueError("Shared prefix is only for a memory probe")
            # Use identical first 24 observations. The histories diverge
            # only for frames 24 to 47, then share a continuation as usual.
            paths[1, :24] = paths[0, :24]
        refs = [data[k][CROP[1:]].astype("f4") for k in ("reference", "second_ref")]
    offsets = None
    if args.track:
        offsets = np.arange(N) - N // 2
        for key in (
            "normal",
            "depth",
            "roughness",
            "position",
            "instance_id",
            "albedo",
        ):
            seq[key] = translated(seq[key], offsets)
        seq["motion_vectors"][1:, :, :, 0] = -np.diff(offsets)[:, None, None]
    methods = {}
    if args.controls:
        methods["RR"] = DLSSRayReconstruction().denoise_sequence
        methods["ReLAX"] = NRDRelaxDenoiser().denoise_sequence
    if args.presets:
        import importlib.util
        import os

        lib = Path("results/cache/rr_profile/_dlss_rr.so")
        spec = importlib.util.spec_from_file_location("_dlss_rr", lib)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)

        def replay(data, hint):
            rr = DLSSRayReconstruction()
            rr._native = native
            os.environ["RR_TEST_HINT"] = str(hint)
            try:
                return rr.denoise_sequence(data)
            finally:
                del os.environ["RR_TEST_HINT"]

        for label, hint in (("RR-D", 4), ("RR-E", 5), ("RR-F", 6)):
            methods[label] = lambda x, hint=hint: replay(x, hint)
    for p in args.weights:
        net = load(p, "cuda", True)
        methods[p.stem] = lambda x, net=net: predict(net, x)
    if not methods:
        raise ValueError("Choose controls or models")
    args.out.mkdir(exist_ok=True, parents=True)
    records, still = [], []
    for name, fn in methods.items():
        if args.memory:
            unit = float(np.mean(refs, dtype="f8"))
            rows = score(seq, paths, fn, name, offsets, unit)
            records.extend(rows)
            save(args.out / "memory.csv", records)
            for axis in ("pixel", "color", "energy"):
                print(
                    name,
                    axis,
                    [
                        round(r["past_share"], 3)
                        for r in rows
                        if r["axis"] == axis and r["common"] in (1, 4, 8, 16, 24, 48)
                    ],
                    flush=True,
                )
            continue
        rows, pair = score(seq, paths, fn, name, offsets)
        records.extend(rows)
        stats = metrics(name, *pair, *refs)
        still.append(stats)
        print(name, stats, flush=True)
        for axis in BANDS:
            x = (
                np.array([r["response"] for r in rows if r["axis"] == axis])
                .reshape(2, N)
                .mean(0)
            )
            print(
                axis,
                np.round(x[[24, 27, 31, 39, 47, 51, 55, 63, 71]], 3),
                round(float((x[80:] * signal()[80:]).mean()), 3),
                flush=True,
            )
        save(args.out / "curve.csv", records)
        save(args.out / "steady.csv", still)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("weights", type=Path, nargs="*")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--presets", action="store_true")
    p.add_argument("--track", action="store_true")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--warm", action="store_true")
    main(p.parse_args())
