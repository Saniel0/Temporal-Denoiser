"""Export a one-frame recurrent model and compare consecutive frames with ONNX Runtime."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
import torch

from temporal_denoiser.model.temporal_filter import model_from_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = model_from_checkpoint(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    ).eval()
    torch.manual_seed(130)
    with torch.inference_mode():
        example = torch.rand(1, 13, 64, 80)
        axes = {
            name: {0: "batch", 2: "height", 3: "width"}
            for name in ("frame", "history", "rgb", "next_history")
        }
        torch.onnx.export(
            model,
            (example, model.initial_state(example)),
            str(args.output),
            opset_version=18,
            dynamo=False,
            input_names=["frame", "history"],
            output_names=["rgb", "next_history"],
            dynamic_axes=axes,
        )
        onnx.checker.check_model(str(args.output))
        session = rt.InferenceSession(
            str(args.output), providers=["CPUExecutionProvider"]
        )
        for h, w in [(64, 80), (57, 91)]:
            x = torch.rand(1, 13, h, w)
            state = model.initial_state(x)
            onnx_state = state.numpy()
            for _ in range(4):
                x = torch.rand_like(x)
                x[:, 11:] = x[:, 11:] * 8 - 4
                pred, state = model(x, state)
                y, onnx_state = session.run(
                    None, {"frame": x.numpy(), "history": onnx_state}
                )
                np.testing.assert_allclose(y, pred.numpy(), rtol=2e-4, atol=2e-5)
                np.testing.assert_allclose(
                    onnx_state, state.numpy(), rtol=2e-4, atol=2e-5
                )
        print("Checked ONNX Runtime on four consecutive frames at both resolutions")


if __name__ == "__main__":
    main()
