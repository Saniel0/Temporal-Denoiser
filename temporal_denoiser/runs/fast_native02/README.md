# Native-resolution DaND students

## Held-out results

Both native students reduced error at object boundaries and in the strongest positive flashes. Fast02 had better HDR- and LDR-FLIP on all 32 scene and sampling combinations. The wider student reduced boundary error by 24.6% at 1 spp and 29.6% at 4 spp. Its HDR-FLIP increased 36.7% and 21.2%, and mean tFlicker increased 5.2% and 0.9%, respectively. The wider model's 4-spp PSNR, SSIM and FovVideoVDP slightly exceeded fast02's. These measurements support keeping fast02 as the release.

Each entry gives the arithmetic mean across the 16 held-out scenes at 1 spp, then at 4 spp. Each scene has 120 frames with a 1,024-spp reference. FovVideoVDP is in JOD and PSNR is in dB. [All 128 original benchmark rows](official_metrics.csv) · [Frozen checkpoints and evaluation protocol](benchmark_protocol.json)

| Metric | DaND, 1 / 4 spp | Fast02, 1 / 4 spp | Compact, 1 / 4 spp | Wider, 1 / 4 spp |
|---|---:|---:|---:|---:|
| HDR-FLIP ↓ | 0.16006 / 0.12648 | 0.16218 / 0.14506 | 0.24086 / 0.19487 | 0.22172 / 0.17583 |
| LDR-FLIP ↓ | 0.13521 / 0.10599 | 0.13586 / 0.12079 | 0.20568 / 0.16421 | 0.18908 / 0.14944 |
| RelMSE ↓ | 0.06474 / 0.05462 | 0.32218 / 0.33188 | 0.19209 / 0.19178 | 0.14202 / 0.14233 |
| SMAPE ↓ | 0.06751 / 0.05702 | 0.07223 / 0.06796 | 0.09407 / 0.07406 | 0.08929 / 0.07121 |
| Log-L1 ↓ | 0.02410 / 0.02009 | 0.02794 / 0.02596 | 0.03554 / 0.02771 | 0.03275 / 0.02622 |
| PSNR ↑ | 28.84 / 30.22 | 27.37 / 27.78 | 26.15 / 27.67 | 26.65 / 28.11 |
| SSIM ↑ | 0.70886 / 0.72557 | 0.68021 / 0.68991 | 0.64877 / 0.68304 | 0.66526 / 0.69296 |
| FovVideoVDP ↑ | 6.93 / 7.54 | 6.76 / 7.20 | 6.46 / 7.12 | 6.60 / 7.24 |
| tWarp_gt ↓ | 0.01999 / 0.01956 | 0.02076 / 0.02026 | 0.02212 / 0.02054 | 0.02179 / 0.02039 |
| tGrad ↓ | 0.02390 / 0.02319 | 0.02562 / 0.02507 | 0.02797 / 0.02573 | 0.02712 / 0.02524 |
| tFlicker ↓ | 0.04076 / 0.03987 | 0.04294 / 0.04221 | 0.04627 / 0.04313 | 0.04519 / 0.04260 |

The native students helped most on strong geometric boundaries. On moving hair strands at 1 spp, the wider model reduced object-edge error by 61%. On the face SSS scene the same error rose 10%. In volumetric fog, the wider student's positive flash tail rose 78% at 1 spp. Across all scenes the wider model reduced the flash tail in 14 of 16 scenes at each sample budget, while its quiet-region flash metric worsened on average at 1 spp. [Per-scene artifact scores](artifact_metrics.csv)

| Metric | DaND, 1 / 4 spp | Fast02, 1 / 4 spp | Compact, 1 / 4 spp | Wider, 1 / 4 spp |
|---|---:|---:|---:|---:|
| object_edge ↓ | 0.14310 / 0.12564 | 0.24965 / 0.24927 | 0.20222 / 0.18879 | 0.18830 / 0.17552 |
| contrast_edge ↓ | 0.10125 / 0.09754 | 0.11337 / 0.11263 | 0.11395 / 0.10993 | 0.11050 / 0.10754 |
| flash_tail ↓ | 0.54444 / 0.51316 | 0.68593 / 0.67798 | 0.62990 / 0.60734 | 0.62428 / 0.59301 |
| quiet_flash ↓ | 0.16664 / 0.15004 | 0.20095 / 0.17835 | 0.20699 / 0.16279 | 0.22547 / 0.16822 |
| bright_error ↓ | 0.09337 / 0.07237 | 0.11108 / 0.09810 | 0.13980 / 0.10490 | 0.13271 / 0.09759 |

## Native 1080p runtime

The RTX 3090 ran the four fixed-size TensorRT engines back-to-back on the same twelve 4-spp Chromatic Lightwell frames. Each model had its own history. CUDA events measured 96 GPU-resident frames per model after warm-up, with model order rotated and reversed. The timing includes input packing and recurrent updates. Rendering, transfers and video encoding are outside the timing. [Frame timings](native_latency.csv)

| Model | Median | 95th percentile |
|---|---:|---:|
| DaND | 46.12 ms | 48.69 ms |
| Fast02 | 7.90 ms | 8.17 ms |
| Compact | 8.37 ms | 8.74 ms |
| Wider | 12.16 ms | 12.89 ms |

On the native clip, mean absolute log-RGB differences from DaND were 0.00778 for fast02, 0.02699 for compact and 0.02346 for wider. The high-spp reference measurements above come from the separate 512 × 512 test sequences. [Native agreement](native_agreement.csv)

Both students passed recurrent checks on CPU, CUDA, Apple MPS and ONNX Runtime. The ONNX check covered four consecutive frames at 64 × 80 and 57 × 91. On native input, mean absolute log-RGB difference between the FP16 engine and its PyTorch model was 0.000260 for compact and 0.000316 for wider. ROCm was unavailable for testing. [Compact parity](compact_parity.csv) · [Wider parity](wide_parity.csv)

## Architecture and training

Both students feed every native input pixel to a spatial encoder and decode RGB at that resolution. At 1080p the first convolution sees 1920 × 1080 temporally accumulated color, albedo and normal. The encoder pools features internally and the decoder uses skips. Fast02 instead averages 3 × 3 input blocks and runs its spatial prior at 640 × 360. Its full-resolution output depends on bilinear upsampling, material modulation, local noisy color and recurrent reconstruction.

| Model | Total parameters | Spatial parameters | Native spatial width |
|---|---:|---:|---:|
| Full DaND | 4,299,902 | 3,848,387 | 64 |
| Fast02 | 3,857,777 | 3,848,387 | Prior runs at one-third resolution |
| Wider native | 255,080 | 243,251 | 16 |
| Compact native, selected | 241,149 | 233,067 | 8 |

The wider student starts from DaND's spatial network. Activation statistics from 66 training sequences determine which channels to retain. Least-squares projections fold the discarded channels into the outgoing convolutions, including the decoder skips. Spatial distillation then fits the smaller network to DaND. The temporal initialization uses fast02's 9,390 non-prior parameters and a new 2,439-parameter native detail head. Both branches train. The compact student further compresses the wider spatial prior, distills it against DaND and uses a pointwise fusion head with two learned history-retention scalars. The selected compact pack adds 7,899 trained parameters for a smooth RGB gain estimated on 16 × 16 blocks. Its base reconstruction retains its own recurrent state. The same correction trial raised the wider model's validation error, so the selected wider pack uses its original output. Each deployed pack is self-contained. [Illumination correction](../../model/illumination.py)

Both models retain linear HDR history in FP32, warp it with backward motion vectors and reject inconsistent depth and normals. Raw radiance reaches the spatial prior. The direct sample contribution at each native pixel is bounded using the spatial prediction and valid reprojected history. This gives a bright path local support while preserving its contribution to the spatial network. The models accept the same six averaged passes as DaND. [Native architectures](../../model/fast_native.py) · [Detail reconstruction](../../model/fast_detail.py)

The wider spatial initialization used 792 distillation updates, followed by 1,584 recurrent updates. The compact spatial initialization used another 792 distillation updates. The temporal fine-tunes alternated existing 128 × 128 paired crops with freshly sampled 160 × 160 windows from the training archives. The compact temporal fine-tune ran 1,584 updates and the wider fine-tune ran 1,056. All windows contained 16 frames. The loss used the 1,024-spp reference, independent noisy views, and the average of both DaND teacher predictions. Supervision included spatial gradients, patch brightness, motion-compensated changes, multi-frame response and rare positive flashes. The existing split contains 264 training and 22 validation sequence IDs. [Spatial calibration](../../scripts/calibrate_fast_native.py) · [First-stage training](../../scripts/train_fast_detail.py) · [Temporal fine-tuning](../../scripts/finetune_fast_native.py)

The following changes are relative to fast02 on the paired validation crops. Negative values mean lower error. The pair-change metric compares frame-to-frame changes in patch brightness between two independent noisy renders of the same sequence. It tests stability that an isolated bright-pixel diagnostic can miss.

| Student | Spp | Contrast edge | Flash tail | Log RGB | Four-frame change error | Independent pair-change error |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 1 | −5.5% | −16.7% | +14.2% | +13.4% | +30.1% |
| Compact | 4 | −10.4% | −19.7% | +4.5% | +3.4% | +26.1% |
| Wider | 1 | −12.4% | −19.1% | −1.7% | +1.8% | +24.3% |
| Wider | 4 | −16.4% | −22.8% | −11.8% | −9.1% | +21.2% |

The wider and compact checkpoints scored 0.9221 and 1.0063 on the validation selection criterion, respectively, with fast02 at 1.0. This criterion assigns 41% of its weight to contrast edges and flash tails. [Selection weights](config.json) · [Compact validation](illumination_validation.jsonl) · [Wider validation](../fast_native_wide02/illumination_validation.jsonl)

## Measurement definitions

- **Object edge** measures absolute error in the horizontal or vertical log-RGB gradient across neighboring pixels with different instance IDs. Instance IDs are used only for scoring.
- **Contrast edge** weights gradient errors by clean-reference contrast, including texture and reflected detail within objects.
- **Flash tail** averages the strongest 0.1% of positive single-frame brightness excursions in each frame after subtracting the reference excursion. A positive excursion means the center frame is brighter than the average of its two neighbors. **Quiet flash** applies the same test where the clean reference changes by less than 0.1 in normalized log brightness on each side.
- **Bright error** weights log-RGB error by squared clean log brightness. The edge, flash and bright-region diagnostics use the first reference frame's exposure scale for the sequence.

The original Stage 4 evaluator samples HDR- and LDR-FLIP every fourth frame. PSNR and SSIM use the project's shared ACES and sRGB conversion. FovVideoVDP evaluates the full 24 fps sequence on the standard FHD display model. The temporal metrics use all frames. Higher PSNR, SSIM and FovVideoVDP are better. Lower values are better for every other metric here.

The test videos use matched low-spp rays and guides, an independent recurrent state per model, and shared reference-derived exposure. The native 1080p timing clip has 12 frames at 4 spp. Its image comparisons measure agreement with DaND. The full-reference test suite has 120 frames for each of the 16 scenes at 512 × 512. [Held-out evaluator](../../scripts/evaluate_fast_detail.py) · [Native DaND comparison](../../scripts/compare_native_detail.py)

## What the outputs look like

The thin-geometry crops show the same native pixels at frame 60. The crop was chosen using clean-reference gradients alone. Both students separate the bright foreground posts from the checkerboard, with visible color variation along the posts. DaND preserves a more even neutral tone. The lossless crops use 2× nearest-neighbor enlargement. [1 spp crop](thin_geometry_1spp.png) · [4 spp crop](thin_geometry_4spp.png)

In the glass scene, the central highlight pulses with fast02 at frame 115. Its brightness is steadier over those three frames in both students. The surrounding surface has visible mottling in both students. This example was selected to show a fast02 failure. It maximizes the 7 × 7 mean positive fast02 brightness excursion after subtracting the reference excursion, in areas where neighboring reference frames differ by less than 0.02 in display RGB mean. The illustration uses the encoded comparison video. All reported metric values use the uncompressed predictions. [Three consecutive frames at 1 spp](firefly_1spp.png)

The compute server holds five-panel videos for thin geometry, glass caustics and Mirror Gallery at both budgets. Each panel preserves the test sequence's full 512 × 512 resolution. The separate native Lightwell video shows the four denoisers in a 2 × 2 layout with each panel at 1920 × 1080. [Server video directory](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast_native02/)

## Running the selected models

Run from the root of `~/Temporal-Denoiser` on the compute server.

```python
from temporal_denoiser.inference import Stage4Denoiser

compact = Stage4Denoiser("temporal_denoiser/runs/fast_native02/illumination.pt", "cuda")
wide = Stage4Denoiser("temporal_denoiser/runs/fast_native_wide02/fp16.pt", "cuda")
output = compact.denoise_sequence(sequence)
```

The PyTorch adapter accepts the same averaged color, albedo, normal, depth, roughness and backward motion vectors as the release. A new sequence starts with empty history. For streaming, carry the 11-channel state returned by the one-frame model. The retained PyTorch packs can regenerate the portable ONNX graphs with `temporal_denoiser.scripts.export_stage4 --optimize-fp16`. The optional fixed-size TensorRT engines use the existing `TensorRTFrame` runner with FP32 GPU frame and history tensors. [Archived models and digests](../fast_guided01/retained_models.json)

The reference benchmark can be repeated on either selected model with the original project command. Use a fresh output path.

```sh
.venv/bin/python -m temporal_denoiser.scripts.benchmark_stage4 \
  --weights temporal_denoiser/runs/fast_native02/illumination.pt \
  --output /tmp/native-compact-repeat.csv
```

The wider model uses `temporal_denoiser/runs/fast_native_wide02/fp16.pt` in the same command. [Original benchmark](../../scripts/benchmark_stage4.py) · [Sequence evaluator](../../../src/metrics/evaluator.py) · [Recurrent HDR and device checks](../../scripts/verify_fast_detail.py)
