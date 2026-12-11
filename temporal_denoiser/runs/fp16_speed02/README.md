# Native 1080p FP16 inference, second optimization pass

This experiment uses the release network, FP16 weight pack, RTX 3090 at its existing 250 W limit, and the previous 46.75 ms engine as the control. That engine has SHA-256 `ae6235a6f39228cf1e78ca19e1576f772daa74b254f7c17e122d175a6b1bd6ba`. Timings measure GPU-resident denoising with each model's own recurrent history. The model accepts the full 1920 × 1080 image.

## Result

Replacing the four local filters' patch extraction with shifted image slices saved 0.45–0.53 ms in the final paired median measurements, approximately 1%. A 5 ms frame budget remains well beyond the measured runtime of the current network. The optional [dynamic FP16 ONNX](sliced_fp16.onnx) uses standard operations and the same weights. The corresponding 3090 engine is `results/cache/fp16_speed02/slice.plan`, SHA-256 `7b2d122b19dbe49f14a97f759c2219e361d7dfcc41662b2b47ed61849a540ee0`. It works with the existing `TensorRTFrame` runner.

| Native 1080p input | Frames timed per engine | Original median / p95 | Sliced filter median / p95 | Fixed-shape sliced filter median / p95 |
|---|---:|---:|---:|---:|
| Scene 15, fresh 120-frame sequence at 4 spp | 720 | 47.71 / 50.15 ms | 47.17 / 49.23 ms | 47.25 / 49.26 ms |
| Scene 16, original 12-frame benchmark clip at 4 spp | 72 | 47.43 / 51.14 ms | 46.98 / 49.85 ms | 47.26 / 49.98 ms |

The final test loaded every input frame onto the GPU, warmed each engine for one pass, and timed six more complete passes. Each engine ran twice in each of the three execution positions. CUDA events included the runner's layout conversion and recurrent state updates. Rendering, input uploads and CPU readback occurred outside the timing. [Scene 15 timings](stream15.csv) · [Scene 16 timings](stream16.csv) · [Streaming benchmark](stream_latency.py)

In independent recurrent comparisons against the original engine, the dynamic candidate's mean absolute log-RGB difference was 0.000129 on the complete native scene 15 and 0.000158 on scene 16. The corresponding mean absolute differences in frame-to-frame log-RGB changes were 0.000160 and 0.000144. These measure agreement with the previous engine. The fresh native sequence has no high-spp quality reference. A separate per-frame synchronized test streamed scene 15 from host RAM and showed greater timing variation, particularly for the fixed-shape candidate. [Scene 15 parity](scene15_slice.csv) · [Scene 16 parity](static_result.csv) · [Synchronized benchmark](compare_engines.py)

## Where the time goes

The model runs a temporal encoder/decoder, reprojects eleven channels of history twice, applies learned filters at four scales, runs the large OIDN-derived spatial U-Net on the accumulated radiance, and blends the estimates. The convolution shapes of the optimized graph imply 1.394 trillion direct-equivalent operations per frame, counting each multiply-add as two. The spatial branch accounts for 1.064 trillion and the temporal network including fusion for 0.330 trillion. Layers producing full-resolution feature maps account for 47% of this work. Including the half-resolution layers brings that share to 77%. Actual kernel algorithms and padding can affect the executed instruction count. [Per-layer arithmetic](convolution_work.csv) · [Earlier layer timings](../fp16_speed01/layer_times.csv)

| Example spatial convolution | Weights excluding bias | Output grid | Direct-equivalent work |
|---|---:|---:|---:|
| 3 × 3, 64 → 64 channels at the first spatial level | 36,864 | 1920 × 1088 | 154.0 GFLOP |
| 3 × 3, 256 → 256 channels at the bottleneck | 589,824 | 120 × 68 | 9.63 GFLOP |

The spatial prior pads 1080 rows to 1088 for its four pooling stages. One full-resolution 64-channel FP16 feature map occupies 255 MiB. The entire FP16 weight pack occupies about 8.2 MiB. The relative costs of moving activations and applying filters at each pixel help explain why parameter count predicts file size more reliably than frame time.

## The OptiX comparison

On the original matched 1080p scene 16 clip, OptiX Temporal AOV took 11.54 ms per GPU invocation and the folded model took 46.75 ms. The timing excludes OptiX guide preparation. The release has 4,299,902 parameters with 35 learned 3 × 3 and five 1 × 1 convolutions. On driver 620.85.02, the two candidate OptiX coefficient tables for RGB/albedo/normal/flow imply 5.95–5.99 million parameters, approximately 39% more. Both tables contain seventeen 3 × 3 and twenty 1 × 1 convolution records. The API does not identify which table it uses. [Matched invocation timings](../fp16_speed01/native1080.csv) · [Parameter estimate and method](../../../docs/03_dataset_and_benchmark_design.md)

A CUDA activity trace of the fourth native frame captured 89 OptiX kernels, including four named convolution/pooling kernels, two named fused-convolution kernels and eight MLP kernels. The comparable folded model invocation launched 104 kernels. For the 13 regular named OptiX convolution launches, multiplying grid X by the kernel's named M-tile size gave a maximum of 522,240 positions at 1920 × 1080, 235,520 at 1280 × 720, and 65,536 at 512 × 512. These match 960 × 544, 640 × 368 and 256 × 256, consistent with half-width/half-height processing after padding. This inference applies to those identifiable launches. The trace labels 62 other kernels as internal and does not establish a complete OptiX architecture or FLOP count. [OptiX launch geometry](optix_geometry.csv) · [OptiX kernel trace](optix_temporal_kernels.csv) · [Our kernel trace](original_engine_kernels.csv) · [NVIDIA denoiser API](https://raytracing-docs.nvidia.com/optix9/api/group__optix__host__api__denoiser.html)

## Native OIDN 2.5.1

OIDN's Ampere CUDA backend selects CUTLASS implicit-GEMM convolution tiles, uses FP16 HWC feature storage and pads channel counts to multiples of eight. Its large U-Net graph requests convolution/pooling and upsample/concatenate/convolution operations. The CUDA engine uses separate upsampling and can split a concatenation followed by a convolution into two convolutions that accumulate into the same output. Other backends can choose different fusions. High quality selects FP32 accumulation. The other quality settings permit FP16 accumulation. [CUDA device and layout](https://github.com/RenderKit/oidn/blob/v2.5.1/devices/cuda/cuda_engine.cu) · [Ampere kernels](https://github.com/RenderKit/oidn/blob/v2.5.1/devices/cuda/cutlass_conv_sm80.cu) · [Kernel selection](https://github.com/RenderKit/oidn/blob/v2.5.1/devices/cuda/cuda_conv.cu) · [Graph construction](https://github.com/RenderKit/oidn/blob/v2.5.1/core/graph.cpp) · [Quality selection and large U-Net](https://github.com/RenderKit/oidn/blob/v2.5.1/core/unet_filter.cpp)

The isolated benchmark loaded all 38 fine-tuned spatial weight and bias tensors into an in-memory copy of the validated large OIDN archive. Both OIDN settings used those same coefficients, GPU-resident guides, fixed exposure, and the same CUDA stream as the portable spatial graph. The 72 timed invocations per variant alternated in 12-frame blocks after warm-up, repeating a native scene 16 input. Each path includes its own input and output transforms. The original implementation and our adaptation have different boundary and numerical behavior. [Spatial-only measurements](oidn_spatial.csv) · [Probe](oidn_spatial_probe.py)

| Spatial branch only | Median | p95 |
|---|---:|---:|
| Folded portable graph compiled with TensorRT | 23.11 ms | 24.96 ms |
| Native OIDN, High math | 26.44 ms | 27.63 ms |
| Native OIDN, Balanced math with the same large weights | 24.76 ms | 26.24 ms |

## Whole-network experiments

Each GPU comparison interleaved candidate and control in alternating or shuffled reverse order, resetting history for each 12-frame pass over the native scene 16 clip. CUDA events included runner input layout conversions. Total measured frames varied from 96 to 120 per variant in these sweeps. Absolute times moved across runs, so compare variants within the same CSV.

- Directly binding packed NHWC frame/history and returning RGB through the history output measured 47.27 ms against 45.73 ms for the control. CUDA graph replay measured 45.66 ms on the control. Sharing the spatial encoder and decoder's full-resolution guide projection increased the engine's activation memory and took 48.78 ms with packed inputs. [Layout and replay](layout.csv)
- Evaluating the first and last spatial levels in four overlapping horizontal stripes took 48.15 ms against 46.96 ms. Replacing the explicit nine-tap patch tensor with shifted image slices took 46.24 ms in that run. [Spatial scheduling](spatial.csv)
- Physically padding narrow convolution channels to multiples of eight took 47.54 ms. Also splitting the temporal decoder's concatenated convolutions took 47.16 ms, against a 46.99 ms control. A single-stream build with five tactic timing iterations took 47.25 ms. [OIDN-inspired variants](oidn_layout.csv)
- Explicit Winograd F(4 × 4, 3 × 3) using standard tensor transforms and batched matrix multiplication took 15.66 ms for one standalone 64-channel 1088 × 1920 convolution. The direct standalone graph took 5.86 ms. These timings include the standalone layout boundaries. [Kernel comparison](conv_algorithm.csv)
- Factoring the spatial nearest and temporal bilinear upsample-convolutions into strided transposed convolutions and fixed reconstruction filters took 51.61 ms against 46.67 ms. The bilinear reconstruction used direct edge strips to preserve clamp and zero-padding behavior. Enabling all available TensorRT tactic-source flags and increasing workspace to 8 GiB gave 46.65 ms. [Factoring and compiler tactics](factored.csv)
- A fixed 1080p specialization of the sliced filter folded 906 constant and shape nodes before compilation. It measured 46.31 ms against 46.79 ms for the control. The dynamic sliced filter measured 46.43 ms in the same sweep. [Specialization](static_result.csv)

The sliced filter uses FP32 softmax and nine weighted views of a replicate-padded image at each pyramid level. Its standalone exporter reproduces the tested dynamic ONNX byte-for-byte. The release model and training implementation use their original operators. Eight recurrent frames at 64 × 80, 57 × 91 and 1 × 3, including black input and nonzero motion, passed on CPU, Apple MPS and ONNX Runtime CPU. ROCm was not exercised. [Exporter](export_sliced_filter.py) · [CPU and ONNX parity](slice_portability.csv) · [MPS parity](slice_mps.csv)

To regenerate the portable candidate using an environment with PyTorch, ONNX and ONNX Runtime, run the following from the project root and choose a new output file.

```bash
.venv/bin/python -m temporal_denoiser.runs.fp16_speed02.export_sliced_filter \
  --weights temporal_denoiser/runs/precision01/fp16.pt --optimize-fp16 \
  --output /tmp/sliced_fp16.onnx
```

On the compute server, the saved engines and experiment build inputs live under `results/cache/fp16_speed02`. The optional TensorRT runtime still lives under `results/cache/fp16_speed01/runtime`. The following command repeats the balanced native scene 16 test and writes a new timing file.

```bash
PYTHONPATH=results/cache/fp16_speed01/runtime:. .venv/bin/python \
  -m temporal_denoiser.runs.fp16_speed02.stream_latency \
  --engines results/cache/fp16_speed01/folded-1080.plan \
    results/cache/fp16_speed02/slice.plan results/cache/fp16_speed02/static.plan \
  --output /tmp/native_scene16_repeat.csv
```
