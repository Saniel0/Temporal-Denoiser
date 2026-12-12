"""CPU/accelerator checks and recurrent ONNX export for a given resolution."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rill.inference import RillDenoiser
from rill.layers import CHANNELS, GUIDES
from rill.model import load
from temporal_denoiser.model.temporal_filter import reprojection


def frames(h, w):
    g = torch.Generator().manual_seed(606)
    for t in range(5):
        x = torch.rand(1, 13, h, w, generator=g)
        x[:, :3] *= (2, 1, 10, 0.1, 2)[t]
        x[:, 3:6, : h // 2] = 0
        x[:, 6:9] = torch.nn.functional.normalize(x[:, 6:9] - 0.5, dim=1)
        x[:, 9] *= 8
        x[:, 11:] = (x[:, 11:] - 0.5) * 8
        yield x.split(CHANNELS, 1)


@torch.inference_mode()
def check(weights, device, export, height, width):
    h, w = height, width
    m = load(weights, device)
    first = next(frames(h, w))
    a = m.empty_state(first[0]).to(device)
    b = torch.zeros_like(a)
    for group in frames(h, w):
        v = tuple(z.to(device) for z in group)
        y, a = m(*v, a)
        scaled, b = m(v[0] * 8, *v[1:], b)
        torch.testing.assert_close(y * 8, scaled, atol=2e-4, rtol=2e-4)
        assert y.isfinite().all() and (y >= 0).all() and y.shape == v[0].shape
        assert a.isfinite().all()
    z = torch.zeros_like(v[0])
    dark, _ = m(z, *v[1:], m.empty_state(z))
    assert dark.abs().max() < 1e-6
    f = torch.zeros(1, 2, 10, 18, device=device)
    f[:, 0] = 1
    grid, _ = reprojection(f)
    line = (
        torch.arange(18, device=device).float().view(1, 1, 1, 18).expand(1, 1, 10, 18)
    )
    shifted = torch.nn.functional.grid_sample(line, grid, align_corners=False)
    torch.testing.assert_close(
        shifted[:, :, :, :-1], line[:, :, :, 1:], atol=2e-5, rtol=0
    )
    seq = {}
    for key, fields in zip(("color", *GUIDES), zip(*frames(17, 25))):
        x = torch.cat(fields).permute(0, 2, 3, 1).numpy()
        seq[key] = x[..., 0] if x.shape[-1] == 1 else x
    adapter = RillDenoiser(weights, device)
    actual = adapter.denoise_sequence(seq)
    np.testing.assert_allclose(actual, adapter.denoise_sequence(seq), atol=1e-5)
    result = {"device": device, "height": h, "width": w, "frames": 5}
    if export:
        import onnxruntime as ort

        model = m.cpu()
        names = ["color", *GUIDES, "history"]
        a = model.empty_state(first[0])
        b = a.numpy()
        torch.onnx.export(
            model,
            (*first, a),
            str(export),
            input_names=names,
            output_names=["rgb", "next_history"],
            opset_version=18,
            dynamo=False,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        rt = ort.InferenceSession(str(export), opts, providers=["CPUExecutionProvider"])
        errs = []
        for group in frames(h, w):
            y, a = model(*group, a)
            r, b = rt.run(None, dict(zip(names, [*(v.numpy() for v in group), b])))
            errs.append(
                [float(np.abs(r - y.numpy()).max()), float(np.abs(b - a.numpy()).max())]
            )
            np.testing.assert_allclose(r, y.numpy(), rtol=4e-4, atol=3e-4)
            np.testing.assert_allclose(b, a.numpy(), rtol=4e-4, atol=3e-4)
        result["ort_max_abs_rgb_state"] = np.max(errs, axis=0).tolist()
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--export", type=Path)
    p.add_argument("--height", type=int, default=57)
    p.add_argument("--width", type=int, default=91)
    check(**vars(p.parse_args()))
