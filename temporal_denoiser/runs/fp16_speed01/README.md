# Native 1080p FP16 inference

The same trained network runs at native 1920 × 1080 throughout these tests. The portable decoder reduced median time from 109.79 to 80.36 ms on a freshly rendered scene 16 clip. Compiling its ONNX graph for the RTX 3090 reduced that to 46.75 ms. The 5 ms target is still open.

| Runtime on the 3090 | Median | p95 |
|---|---:|---:|
| Starting FP16 PyTorch | 109.79 ms | 112.27 ms |
| Portable optimized PyTorch | 80.36 ms | 88.81 ms |
| TensorRT, original FP16 graph | 52.30 ms | 59.00 ms |
| TensorRT, optimized FP16 graph | 46.75 ms | 50.61 ms |
| OptiX Temporal AOV baseline | 11.54 ms | 11.99 ms |

These are GPU-resident denoising times on a 250 W RTX 3090. The comparison uses the same twelve native scene 16 frames at 4 spp, one warm-up pass and four measured passes with independent recurrent history per pass. The model timing includes input layout conversion by the runner. OptiX timing covers the invocation with its GPU guides prepared. Scene rendering, CPU uploads, readback and graphics interop are outside these times. The probe rendered scene times 48–59 directly into the ignored server cache. [Native results](native1080.csv) · [Reproducer](native_probe.py)

A repeat on the idle GPU clocked the same 46.75 ms engine at 44.48 ms median and 53.30 ms p95. A second engine built with the highest TensorRT optimization level and full tiling search scored 45.66 ms median and 50.02 ms p95 on that run. The comparison videos use the first engine. [Matched repeat timings](native_tuned.csv)

## What changed

At four spatial decoder levels, the released model repeats each low-resolution feature into a 2 × 2 block, concatenates it with a skip feature and applies a 3 × 3 convolution. Convolution is linear over the two input channel groups. The inference loader combines the repetition and the low-resolution kernel into one stride-two transposed convolution, applies the original skip kernel separately, then sums before the original activation. The effective kernels are constructed from the FP16 pack in FP32 at load time. Full-resolution features use channels-last storage for PyTorch CUDA inference. All learned layers, image samples and recurrent updates are retained. The change in accumulation order produces small FP16 differences. [Decoder implementation](../../model/inference_decoder.py)

The original convolutions require 1.634 trillion direct-equivalent floating-point operations per 1080p frame, counting a multiply-add as two operations. The rewrite removes 0.241 trillion. A six-frame profile of the first optimized TensorRT engine attributed 29.81 ms to its 44 convolution-containing stages out of 39.93 ms of reported layer time. The two most expensive full-resolution 64-channel convolutions each took about 2 ms. Parameter count alone does not capture how often a filter runs at full resolution. [Per-layer profile](layer_times.csv)

In the matched synthetic 1080p benchmark, starting FP16 measured 104.97 ms, optimized PyTorch 73.89 ms, original ONNX with TensorRT 49.31 ms, and optimized ONNX with TensorRT 45.75 ms. cuDNN autotuning gave 105.29 ms versus 104.79 ms on the starting network in a separate run. A decoder layout change alone reached 85.76 ms. A nine-tap slice rewrite and cuDNN autotuning both tested slower than the folded decoder. [Eager timings](eager_latency.csv) · [Original engine](trt_original_latency.csv) · [Folded engine](trt_folded_latency.csv)

## Quality and portability

The optimized PyTorch path and the starting FP16 path were compared against the same 1,024-spp references on moving shadows, glossy reflections, fog and hair. Each scene ran for 120 consecutive 512 × 512 frames at both 1 and 4 spp. Mean HDR-FLIP changed from 0.106622 to 0.106631, and mean tWarp_gt from 0.0148915 to 0.0148921. The largest absolute HDR-FLIP change on any scene/SPP pair was 0.000164. On the separate native 1080p clip, the optimized compiled graph's mean absolute log-RGB difference from the starting FP16 predictions was 0.000280. Mean absolute difference between their frame-to-frame log-RGB changes was 0.000186. [Held-out scores](quality.csv)

The portable PyTorch implementation passed CPU and Apple MPS recurrent parity checks. A border-specific regression covers all four upsampling phases. The dynamic [ONNX export](fp16.onnx) passed ONNX Runtime CPU checks at 64 × 80 and 57 × 91. ROCm execution and in-game graphics interop remain untested. The PyTorch and ONNX paths have no TensorRT dependency.

## Native 1080p comparison videos

Each video shows the release FP32 model on the left and the exact 46.75 ms FP16 engine on the right. Each model receives the same freshly rendered 1920 × 1080 input at 4 spp, starts with empty history and maintains its own history for 120 frames at 24 fps. The corrected widescreen camera preserves the square benchmark's vertical field of view and adds scenery on the sides. The earlier renders held the horizontal angle fixed, cropping the top and bottom. Labels sit above the native images. [Render and verification script](compare_videos.py)

| Scene | Playback | Pixels per million differing by more than one 8-bit level in any channel | Mean absolute log-RGB difference before tone mapping |
|---|---|---:|---:|
| 15 · Kinetic Mirror Gallery | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fp16_speed01/15_kinetic_mirror_gallery_4spp_fullframe_1080p_fp32_vs_fp16.mp4) | 4.13 | 0.000204 |
| 16 · Chromatic Lightwell | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fp16_speed01/16_chromatic_lightwell_4spp_fullframe_1080p_fp32_vs_fp16.mp4) | 8.74 | 0.000195 |

Both panels use the benchmark exposure and sRGB tone-mapping pipeline. The MP4s use H.264 High with 4:2:0 chroma, explicit BT.709 matrix and primaries, and the sRGB transfer curve. Mean absolute playback conversion error per channel ranged from 1.20 to 1.49 display levels out of 255. For pixel-level inspection, every decoded RGB frame of each FFV1 master matched the source panels byte-for-byte. The figures in the table compare the models before video encoding. [Scene 15 verification](15_kinetic_mirror_gallery_fullframe_video.json) · [Scene 16 verification](16_chromatic_lightwell_fullframe_video.json)

## Use on the server

For the portable model, load the original FP16 pack with the optimization enabled. GPU inference expects a packed FP32 frame and retains FP32 HDR history.

```python
from temporal_denoiser.inference import Stage4Denoiser

denoiser = Stage4Denoiser(
    "temporal_denoiser/runs/precision01/fp16.pt", "cuda", optimize_fp16=True
)
```

For the compiled path, run from the project root and include the isolated server runtime with `export PYTHONPATH="results/cache/fp16_speed01/runtime:."`. The experiment used TensorRT 10.16.1.11, PyTorch 2.15.0+cu132 and driver 620.85.02.

```python
import torch
from temporal_denoiser.scripts.tensorrt_stage4 import TensorRTFrame

model = TensorRTFrame("results/cache/fp16_speed01/folded-1080.plan")
with torch.inference_mode():
    history = model.initial_state(first_frame)
    for frame in frames:
        rgb, history = model(frame, history)
```

The engine accepts batch-one CUDA FP32 tensors of shapes `[1,13,1080,1920]` and `[1,11,1080,1920]` and executes on the current PyTorch stream. Reset history at a cut. Build a new engine from the portable ONNX for another resolution, GPU or incompatible runtime. The dynamic-profile build hit an internal compiler assertion on this installation, so the builder specializes the dimensions. The portable ONNX retains dynamic batch, height and width.

```bash
.venv/bin/python -m temporal_denoiser.scripts.tensorrt_stage4 \
  --onnx temporal_denoiser/runs/fp16_speed01/fp16.onnx --fixed-size 1080 1920 \
  --output results/cache/fp16_speed01/rebuilt-1080.plan
```
