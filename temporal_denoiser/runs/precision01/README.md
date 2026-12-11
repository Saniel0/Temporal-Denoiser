# Release precision experiments on the RTX 3090

The FP16 pack cut denoising time by 27% at 720p. The calibrated INT8 and FP8 packs reduced the file size by 71% and ran at approximately the same speed as FP16. All three kept mean motion-compensated temporal error within 0.004% of the release on four complete stress sequences.

| Weights | File size (decimal MB) | 512 × 512 | 1280 × 720 | 1920 × 1080 |
|---|---:|---:|---:|---:|
| [Release](../../../results/weights/temporal_finetuned.ckpt) | 17.22 | 17.52 ms | 64.96 ms | 151.13 ms |
| [FP16](fp16.pt) | 8.62 | 13.38 ms | 47.29 ms | 113.28 ms |
| [Fitted INT8](int8_fit.pt) | 5.04 | 13.40 ms | 47.58 ms | 113.36 ms |
| [Fitted FP8 E4M3FN](fp8_fit.pt) | 5.04 | 13.41 ms | 47.69 ms | 114.52 ms |

Each timing is the median of 40 batch-one, GPU-resident recurrent frames after eight warm-up frames, using CUDA events. Inputs are synthetic at the stated render resolution. Game rendering, graphics interop, transfers, upscaling and video encoding are outside the timing. The control uses the release's normal PyTorch FP32 inference with the default cuDNN TF32 setting enabled. The server used PyTorch 2.15.0+cu132, driver 620.85.02 and an RTX 3090. Across two runs, FP16 measured 45.95–47.29 ms at 720p. In a separate four-frame FP16 profile at 720p, cuDNN convolutions accounted for 29.0% of self GPU time and tensor concatenation for 25.6%. [Final medians and p95](latency_final.csv) · [Initial run](latency.csv) · [Fitted pack repeat](latency_fit.csv)

## Conversion and quality

The source is the validation-selected update 2,800, SHA-256 `94f60a6e466ebb29940c207a32313c75d106491cdc778b6164f4f63100adc6ce`. FP16 rounds the weights directly. CUDA runs FP16 convolutions while the input, HDR normalization, motion grids and eleven-channel recurrent state use FP32.

The fitted eight-bit packs use post-training calibration. The converter reads two training crops per archetype, runs eight consecutive frames at 1 and 4 spp, and samples the input patches of each large convolution. As it rounds a group of weights, it uses those activations to compensate the rounding error in the remaining weights. Groups of 64 coefficients share a scale. This stores 3,824,640 of 4,299,902 parameters at eight bits. Biases and convolution tensors with fewer than 65,536 weights use FP16. Both packs expand once at load time and use the FP16 convolution path on the 3090. The procedure uses no gradient updates or test sequences. [Conversion code](../../scripts/fit_precision.py)

| Variant | HDR-FLIP ↓ | Log-L1 ↓ | tWarp_gt ↓ | tFlicker ↓ |
|---|---:|---:|---:|---:|
| Release | 0.106695 | 0.015478 | 0.0148914 | 0.0305513 |
| FP16 | 0.106622 | 0.015489 | 0.0148915 | 0.0305519 |
| Fitted INT8 | 0.106581 | 0.015488 | 0.0148919 | 0.0305512 |
| Fitted FP8 | 0.106573 | 0.015495 | 0.0148917 | 0.0305515 |

The table gives equal weight to eight scene/SPP combinations. Moving shadows, glossy reflections, volumetric god-rays and moving hair each have 120 frames at 512 × 512, tested at both 1 and 4 spp against 1,024-spp references. Each model starts with fresh history and carries its own predictions. Temporal errors use every frame, and HDR-FLIP samples every sixteenth frame with a shared exposure. Small differences in the mean can cancel across scenes. The largest absolute change in any one case's HDR-FLIP was 0.00087 for FP16, 0.00113 for fitted INT8 and 0.00118 for fitted FP8. Across all 22 held-out validation seeds, the respective changes in mean validation log-RGB error were +0.0205%, +0.0136% and +0.1009% on paired 16-frame crops at 1 and 4 spp. [Per-scene scores](quality.csv) · [Fitted per-scene scores](quality_fit.csv) · [Validation rows](validation.csv)

Direct eight-bit rounding produced much larger errors. The 4.34 MB INT8 and 4.35 MB FP8 diagnostic packs reached mean HDR-FLIP of 0.37544 and 0.13457. An additional CUDA run used native cuDNN INT8 weights and activations in all 18 spatial encoder and decoder convolutions, with activation ranges from 11 training crops. That path took 130.56 ms at 720p and scored 0.37623 HDR-FLIP. These measurements apply to this eager PyTorch implementation. Native FP8 arithmetic requires other hardware.

## RR integration

The game supplies six inputs, packed into 13 channels. The archive RR adapter already passes all six to NGX. The model generates history, exposure normalization and disocclusion confidence internally. It consumes no reference frames, individual samples, sample count, instance IDs, reflected-object motion or specular hit distance. [Sequence input packing](../../inference.py) · [Reconstruction](../../model/temporal_filter.py) · [Archive RR adapter](../../../src/baselines/dlss_rr.py)

| Model input | Streamline RR resource | Adapter work |
|---|---|---|
| Linear HDR noisy RGB | Scaling input color | Undo time-varying pre-exposure before recurrence and restore the expected output exposure. |
| Linear diffuse albedo | Albedo | Decode in linear space. The release was trained with the project's legacy albedo and was tested here with the corrected diffuse guide. |
| World-space shading normal | Normals or packed normal/roughness | Unpack, rotate view-space normals to world space when needed, normalize hits and zero misses. |
| Positive linear view Z | Linear depth or hardware depth | Linearize with the game's projection and depth convention and match the model's 10,000 miss value. |
| Surface roughness | Roughness or packed normal alpha | Decode the linear roughness convention into the scalar guide. |
| Backward pixel XY flow | Motion vectors | Convert units, orientation and jitter convention so each vector maps a current pixel center to the previous input frame. |

An active RR integration supplies the guide types. An ordinary Super Resolution integration alone can omit the material guides. An OptiScaler backend still needs texture binding, render subrects, history resets on cuts or size changes, and a separate upscale stage whenever output resolution exceeds render resolution. No game integration was exercised here. [NVIDIA RR integration guide](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md) · [OptiScaler features](https://github.com/optiscaler/OptiScaler/blob/master/Features.md)

NVIDIA reports FP8 training and inference for its DLSS 4 transformer RR on supported hardware. The project's 3090 trace found 6,281,408 bytes of initialization uploads consistent with FP16 coefficients for the default NGX preset. The trace measures transfers and leaves kernel arithmetic undetermined. [NVIDIA technical report, section 3](https://research.nvidia.com/labs/adlr/DLSS4/) · [Local preset measurement](../../../docs/03_dataset_and_benchmark_design.md#31-stress-test-scenes)

## Scene 16 video

The original four-panel comparison was rendered to `results/videos/precision01/16_chromatic_lightwell_4spp.mp4`. That historical render is no longer present on the compute server. Left to right, the panels show the release, FP16, fitted FP8 and fitted INT8. All use the same four-sample average, corrected guides and fixed exposure of 2.54083. The H.264 file decodes to 120 frames at 24 fps and 2048 × 542, including a label above each native 512 × 512 image.

## Running the variants

From the project root, use `Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", "cuda")` and call `denoise_sequence(seq)`. Swap in `int8_fit.pt` or `fp8_fit.pt` for the calibrated packs. For a live frame loop, use the resulting `.model`, initialize history with `model.initial_state(frame)`, then call `rgb, history = model(frame, history)` under `torch.inference_mode()`. Only the diagnostic `int8.pt` supports the optional `native_int8=True` argument.

The [FP16 ONNX graph](fp16.onnx) exposes FP32 frame/history inputs and RGB/history outputs, and stores all 40 convolution weight tensors in FP16. It passed ONNX Runtime CPU checks over four recurrent frames at both even and odd image sizes. All five PyTorch packs ran on CPU, CUDA and Apple MPS. ROCm and in-game ONNX execution remain unmeasured.

To reproduce the weight conversion in a fresh directory on the server, run the following from the repository root.

```bash
p=temporal_denoiser/runs/precision02
.venv/bin/python -m temporal_denoiser.scripts.pack_precision --output "$p" --calibrate-int8
.venv/bin/python -m temporal_denoiser.scripts.fit_precision --output "$p"
.venv/bin/python -m temporal_denoiser.scripts.benchmark_precision quality --packs "$p" --output "$p/quality.csv" --variants release fp16 int8_fit fp8_fit
.venv/bin/python -m temporal_denoiser.scripts.benchmark_precision latency --packs "$p" --output "$p/latency.csv" --variants release fp16 int8_fit fp8_fit
```
