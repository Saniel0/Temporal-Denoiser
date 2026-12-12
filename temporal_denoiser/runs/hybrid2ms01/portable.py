"""Portable recurrent inference and parity checks. All model inputs are averaged render passes."""

import argparse
import json
from copy import deepcopy

import torch

from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.runs.hybrid2ms01.model import load_model, make_model
from temporal_denoiser.runs.latency2ms_scout01.latency_probe import NAMES


class PackedFrame(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.filter = model

    def initial_state(self, frame):
        return self.filter.empty_state(frame)

    def forward(self, frame, history):
        return self.filter(*frame.split((3, 3, 3, 1, 1, 2), 1), history)


class HybridDenoiser(Stage4Denoiser):
    """Reuse the Stage 4 sequence API and the Cycles six-pass packing convention."""

    def __init__(self, weights, device="cpu", half=False):
        self.name = "RELAX-inspired hybrid"
        self.device = torch.device(device)
        self.model = PackedFrame(load_model(weights, device, half)).eval()


def clip(h, w):
    g = torch.Generator().manual_seed(4103)
    for t in range(5):
        rgb = torch.rand(1, 3, h, w, generator=g).square() * (10 if t in (2, 3) else 1)
        albedo = torch.rand(1, 3, h, w, generator=g)
        normal = torch.nn.functional.normalize(
            torch.randn(1, 3, h, w, generator=g), dim=1
        )
        depth = torch.rand(1, 1, h, w, generator=g) * 3 + 0.1
        rough = torch.rand(1, 1, h, w, generator=g)
        flow = 2 * torch.randn(1, 2, h, w, generator=g)
        yield rgb, albedo, normal, depth, rough, flow


@torch.inference_mode()
def verify(args):
    torch.manual_seed(8143)
    torch.set_num_threads(2)
    model = (
        load_model(args.weights, "cpu")
        if args.weights
        else make_model(args.setup).eval()
    )
    target = deepcopy(model).to(args.device)
    session = None
    if args.onnx:
        import onnx
        import onnxruntime as ort

        example = next(clip(59, 73))
        # Trace the general padding branch and export the crop extents as tensor sizes.
        if model.tile > 1 and not (59 % model.tile or 73 % model.tile):
            raise ValueError("An uneven example is required")
        axes = {name: {0: "B", 2: "H", 3: "W"} for name in (*NAMES[:-1], "rgb")}
        axes.update(
            {
                name: {0: "B", 2: "tiles_y", 3: "tiles_x"}
                for name in ("history", "next_history")
            }
        )
        torch.onnx.export(
            model,
            (*example, model.empty_state(example[0])),
            args.onnx,
            opset_version=18,
            dynamo=False,
            input_names=list(NAMES),
            output_names=["rgb", "next_history"],
            dynamic_axes=axes,
        )
        onnx.checker.check_model(args.onnx)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            args.onnx, opts, providers=["CPUExecutionProvider"]
        )
    maxima = {"rgb_abs": 0.0, "state_abs": 0.0, "scale_abs": 0.0}
    if session:
        maxima.update(ort_rgb_abs=0.0, ort_state_abs=0.0)
    for h, w in ((59, 73), (60, 84), (48, 64), (1, 7)):
        inputs = list(clip(h, w))
        base = model.empty_state(inputs[0][0])
        other = base.to(args.device)
        scaled = base.clone()
        ortstate = base.numpy()
        for frame in inputs:
            rgb, base = model(*frame, base)
            y, other = target(*(x.to(args.device) for x in frame), other)
            scaled_rgb, scaled = model(frame[0] * 8, *frame[1:], scaled)
            assert rgb.shape == frame[0].shape

            def check(key, a, b):
                a, b = a.cpu(), b.cpu()
                torch.testing.assert_close(a, b, rtol=0.0007, atol=0.00025)
                maxima[key] = max(maxima[key], (a - b).abs().max().item())

            check("rgb_abs", rgb, y)
            check("state_abs", base, other)
            check("scale_abs", rgb, scaled_rgb / 8)
            if session:
                values = [x.numpy() for x in frame] + [ortstate]
                ort_rgb, ortstate = session.run(None, dict(zip(NAMES, values)))
                check("ort_rgb_abs", rgb, torch.from_numpy(ort_rgb))
                check("ort_state_abs", base, torch.from_numpy(ortstate))
    print(json.dumps(maxima), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights")
    p.add_argument("--setup", default="tile3wide")
    p.add_argument("--device", default="cpu")
    p.add_argument("--onnx")
    verify(p.parse_args())
