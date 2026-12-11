# FP16 release weights

The FP16 checkpoint holds the fine-tuned release weights rounded to half precision. The CUDA path uses FP16 convolutions and retains FP32 frame inputs and HDR history. The dynamic ONNX graph stores all 40 convolution weight tensors in FP16. [Checkpoint](fp16.pt) · [ONNX graph](fp16.onnx) · [Precision measurements and RR guide mapping](../../docs/precision01/)

From the repository root, use `Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", "cuda")` and call `denoise_sequence(seq)`. For streaming inference, initialize history with `model.initial_state(frame)` and pass the returned history into each subsequent call under `torch.inference_mode()`. [Adapter](../../inference.py)

To regenerate the FP16 pack and run the release comparison on the compute server, choose a fresh output directory.

```sh
p=results/cache/fp16_repeat
.venv/bin/python -m temporal_denoiser.scripts.pack_precision --output "$p"
.venv/bin/python -m temporal_denoiser.scripts.benchmark_precision quality --packs "$p" --output "$p/quality.csv"
.venv/bin/python -m temporal_denoiser.scripts.benchmark_precision latency --packs "$p" --output "$p/latency.csv"
```
