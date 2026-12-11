# Two-fifths spatial prior with an INT8 encoder

The retained graph runs the fast02 spatial weights on a 768 × 432 grid for a 1920 × 1080 input. Nine encoder convolutions use calibrated INT8 weights and activations. Recurrent input, output and history use FP32. The 22-sequence validation finished at both sample budgets. Native 1080p timing and the 16-scene full-reference benchmark were outstanding when the experiment stopped. [Model](two-fifths-encoder.onnx) · [Calibration](two-fifths-encoder.json) · [Validation](precision_validation.csv) · [Comparison with fast02](../fast_guided01/)

From the repository root, supply FP32 arrays in NCHW layout. Each frame has the same 13 channels as DaND. The returned history belongs to that stream and image resolution. [Input conventions](../../inference.py)

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "temporal_denoiser/runs/fast_fractional01/two-fifths-encoder.onnx",
    providers=["CPUExecutionProvider"],
)
history = np.zeros_like(frames[0][:, :11])
for frame in frames:
    rgb, history = session.run(["rgb", "next_history"], {"frame": frame, "history": history})
```

For further PyTorch research, load the equivalent floating-point architecture using a fresh in-memory copy of the committed fast02 pack.

```python
import torch
from temporal_denoiser.model.precision import inference_model

pack = torch.load("temporal_denoiser/runs/fast02/fp16.pt", map_location="cpu", weights_only=True)
pack.update(architecture="fast_fractional_v1", spatial_stride=2.5)
model = inference_model(pack, "cuda")
```
