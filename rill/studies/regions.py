"""Measure detail inside translucent tissue, spill onto water and detail on paving."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F

from rill.evaluate import predict
from rill.model import load
from src.baselines.dlss_rr import DLSSRayReconstruction, _archive_frame, _projection
from src.baselines.nrd_relax import NRDRelaxDenoiser
from src.data.dataset import load_sequence_npz
from src.metrics.evaluator import auto_exposure_for_reference, hdr_to_srgb


class AlterHistory:
    """Ablate Recall without changing the current samples, guides or learned weights."""

    def __init__(self, net, mode):
        self.net = net
        self.empty_state = net.empty_state
        self.mode = mode

    def __call__(self, *inputs):
        h = inputs[-1]
        if self.mode == "half_rgb":
            low = F.avg_pool2d(h[:, :3], 2)
            rgb = F.interpolate(
                low, scale_factor=2, mode="bilinear", align_corners=False
            )
            h = torch.cat((rgb, h[:, 3:]), 1)
        elif self.mode == "half_feature":
            low = F.avg_pool2d(h[:, 5:], 2)
            hidden = F.interpolate(
                low, scale_factor=2, mode="bilinear", align_corners=False
            )
            h = torch.cat((h[:, :5], hidden), 1)
        elif self.mode == "reset":
            h = torch.zeros_like(h)
        else:
            raise ValueError(self.mode)
        return self.net(*inputs[:-1], h)


def blur(x, k):
    return F.avg_pool2d(x[:, None], k, 1, k // 2, count_include_pad=False)[:, 0]


def dilate(x, rad):
    return F.max_pool2d(x.float()[:, None], 2 * rad + 1, 1, rad)[:, 0].bool()


def masks(scene, roughness):
    r = torch.as_tensor(roughness).float()
    if scene == 15:
        pavement = torch.zeros_like(r, dtype=torch.bool)
        for k in range(7):
            pavement |= (r - (0.045 + 0.016 * k)).abs() < 0.0006
        pavement[:, : int(0.6 * r.shape[1])] = False
        return {"paving": pavement}
    bell = (r - 0.14).abs() < 0.0006
    thread = (r - 0.43).abs() < 0.0006
    animal = bell | thread
    for v in (0.37, 0.42, 0.29):
        animal |= (r - v).abs() < 0.0006
    water = ~animal
    return {
        "bell": bell,
        "interior": ~dilate(~bell, 2),
        "thread_lace": thread,
        "near": water & dilate(thread, 2) & ~dilate(animal & ~thread, 3),
        "far": water & dilate(thread, 8) & ~dilate(animal, 5),
    }


def measure(scene, roughness, ref, predictions, exposure, second=None):
    """If provided, second is another independent reference of equal quality."""
    regions = masks(scene, roughness)

    def light(x):
        return torch.log1p(torch.as_tensor(x).float() * exposure).mean(-1)

    a = light(ref)
    b = a if second is None else light(second)
    truth = (a + b) / 2
    # Cross-power between independent references removes uncorrelated noise
    # from the denominator on noisy, full-resolution crops.
    high_a, high_b = a - blur(a, 5), b - blur(b, 5)
    mid_a, mid_b = blur(a, 3) - blur(a, 11), blur(b, 3) - blur(b, 11)
    for name, rgb in predictions.items():
        p = light(rgb)
        display = torch.from_numpy(hdr_to_srgb(rgb, exposure))
        high, mid = p - blur(p, 5), blur(p, 3) - blur(p, 11)
        for zone, m in regions.items():
            n = int(m.sum())
            if n < 64:
                continue

            def transfer(y, x1, x2, m=m, n=n):
                den = (x1[m] * x2[m]).sum()
                if den < 0.00001 * n:
                    return None
                return float((y[m] * (x1[m] + x2[m]) * 0.5).sum() / den)

            yield {
                "scene": scene,
                "model": name,
                "region": zone,
                "pixels": n,
                "mean_log": float(p[m].mean()),
                "bias": float((p - truth)[m].mean()),
                "bright": float((display.mean(-1)[m] > 0.95).float().mean()),
                "clipped": float((display.amin(-1)[m] > 0.999).float().mean()),
                "fine": transfer(high, high_a, high_b),
                "medium": transfer(mid, mid_a, mid_b),
            }


def probe(scene, weights, hints=False):
    path = next(Path("data/test").glob(f"{scene}_*.npz"))
    raw = load_sequence_npz(path, spp=1)
    seq = {
        k: v[56:80].copy()
        if isinstance(v, np.ndarray) and v.ndim and len(v) == 120
        else v
        for k, v in raw.items()
        if k != "samples_4spp"
    }
    del raw
    ref = seq["reference"][-8:].astype("f4")
    exp = auto_exposure_for_reference(ref)
    preds = {"reference": ref}
    if hints:
        # Use the project's optional benchmark-only adapter with a preset hint.
        import importlib.util

        lib = Path("results/cache/rr_profile/_dlss_rr.so")
        spec = importlib.util.spec_from_file_location("_dlss_rr", lib)
        rr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rr)
        frames = [
            _archive_frame(seq, t, _projection(seq["x_fov"], 512, 512))
            for t in range(24)
        ]
        for label, hint in (("RR", 0), ("RR-D", 4), ("RR-E", 5), ("RR-F", 6)):
            os.environ["RR_TEST_HINT"] = str(hint)
            with TemporaryDirectory() as logs:
                out = rr.reconstruct(24, 512, 512, frames.__getitem__, logs)
            preds[label] = out[-8:].clip(0)
            print(
                scene,
                label,
                "max delta to default",
                abs(preds[label] - preds["RR"]).max(),
                flush=True,
            )
        del os.environ["RR_TEST_HINT"]
    else:
        preds["RR"] = DLSSRayReconstruction().denoise_sequence(seq)[-8:]
    preds["ReLAX"] = NRDRelaxDenoiser().denoise_sequence(seq)[-8:]
    for path in weights:
        net = load(path, "cuda", True)
        modes = [path.stem]
        if path.stem == "recall":
            modes += ["half_rgb", "half_feature", "reset"]
        for mode in modes:
            model = net if mode == path.stem else AlterHistory(net, mode)
            preds[mode] = predict(model, seq)[-8:].permute(0, 2, 3, 1).cpu().numpy()
    yield from measure(scene, seq["roughness"][-8:], ref, preds, exp)


def save(path, rows):
    with path.open("w") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--hints", action="store_true")
    args = p.parse_args()
    save(args.out, (r for i in [16, 15] for r in probe(i, args.weights, args.hints)))
