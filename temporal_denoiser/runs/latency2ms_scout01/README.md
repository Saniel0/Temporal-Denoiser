# Two temporal denoiser pilots under a 2 ms budget

On the RTX 3090, both trained designs stayed under 2 ms in the optional fixed-size TensorRT deployment throughout a 96-frame timing sample. The analytical part of the hybrid also achieved this in eager PyTorch. It had slightly lower validation HDR-FLIP than the trained hybrid. This makes the analytical filter the control to beat for the next experiment.

## Native GPU timings

Chromatic Lightwell, 1920 × 1080 input and output, 4 spp, batch one, RTX 3090 at its 250 W limit. Each entry covers eight measured passes through the same twelve consecutive frames after warm-up. History starts empty for each pass and advances every frame. CUDA events cover GPU-resident render passes through linear HDR output and the next history, including per-frame exposure estimation, reprojection, reconstruction and any TensorRT layout copies. Rendering, device uploads, host readback and Blender compositor overhead are outside the measurement.

| Design and backend | Median ms | p95 ms | Maximum ms |
|---|---:|---:|---:|
| Learned tile history, eager PyTorch | 1.944 | 2.365 | 2.393 |
| Learned tile history, TensorRT | 1.281 | 1.300 | 1.326 |
| Hybrid with native history, eager PyTorch, untrained timing control | 3.699 | 4.100 | 4.600 |
| Hybrid with native history, TensorRT, untrained timing control | 4.639 | 5.078 | 6.042 |
| Hybrid with tile history, eager PyTorch | 2.370 | 3.140 | 3.224 |
| Hybrid with tile history, TensorRT | 1.470 | 1.547 | 1.558 |
| Analytical tile filter alone, eager PyTorch, separate run | 1.421 | 1.448 | 1.461 |

The learned models use ordinary PyTorch operators. Convolutions use FP16 at inference, and scale, radiance, grids and persistent history use FP32. The TensorRT probe exports standard ONNX operators at 1080p and compiles them in memory. Across the native clip, the largest per-frame mean absolute log-RGB difference from eager inference was 0.000039 for the trained learned-state model and below 0.000001 for the trained tile hybrid. The standalone analytical state and its upsampled RGB matched the same stage in the hybrid exactly on all twelve frames. Other GPU architectures, backend parity beyond CUDA eager and TensorRT, odd dimensions, and compositor timing are open.

## Architectures

Both students pool the averaged color and deployable guides onto a 480 × 270 grid. Two 16-channel 3 × 3 convolutions and a pointwise output layer predict coarse RGB, material modulation, and sixteen blend weights per tile. Pixel shuffle maps the weights back to individual native pixels. The two hidden convolutions start from matching random weights. Neither student inherits a spatial prior or uses teacher targets.

- **Learned history.** Four learned features and four geometry channels cross frames. Backward flow reprojects the state. Depth, normals and bounds control history reuse. The network estimates spatial radiance and blends it with the native current measurement.
- **Hybrid tile history.** The state holds slowly accumulated RGB, responsive luminance, effective age, a running absolute deviation, normals and log depth. Disagreement between the fast and slow estimates shortens reuse when it exceeds local variability. The same compact network sees the raw-color summary, guides and temporal statistics. It can blend its spatial estimate with upsampled analytical RGB and reintroduce some native noisy input.
- **Analytical control.** The control returns the bilinearly upsampled slow RGB from the hybrid. It uses combined radiance, depth, normals and backward flow. The project’s Vulkan RELAX benchmark is a separate implementation.

## Training and validation

Each student ran 264 AdamW updates from random initialization, using one randomly selected 16-frame 128 × 128 crop from every training ID. Both received the same two independent ray draws, reference, guides, augmentation and sample count per update. Updates alternated 1 and 4 spp. The targets were the archived 1,024-spp references and the data used the corrected diffuse guide. Supervision included normalized log-RGB, relative radiance error, spatial gradients, motion-compensated changes, patch errors over one, four and eight frames, and paired-draw consistency. The comparison uses the checkpoint at the fixed endpoint.

Validation used the same 22 held-out sequence IDs and the same 16-frame 192 × 192 crops at each sample count. Log-RGB error averages both independent draws. Pair-change measures disagreement between their predicted changes in patch brightness. HDR-FLIP uses the first draw, frames 0, 4, 8 and 12, and reference-derived exposure. Each sequence contributes equally. These crop results have a different exposure and sampling protocol from the published full-scene benchmark.

| Method | HDR-FLIP, 1 / 4 spp | Normalized log-RGB MAE, 1 / 4 spp | Pair-change error, 1 / 4 spp |
|---|---:|---:|---:|
| Learned history | 0.50515 / 0.47761 | 0.21737 / 0.19593 | 0.04791 / 0.03232 |
| RELAX-inspired tile hybrid | 0.27453 / 0.21761 | 0.10735 / 0.08442 | 0.08716 / 0.04826 |
| Analytical tile filter alone | 0.27358 / 0.21554 | — | — |
| Existing DaND-fast (fast02) | 0.16387 / 0.14580 | 0.06115 / 0.05693 | 0.01874 / 0.01172 |

Resetting the tile hybrid's history before every frame increased HDR-FLIP to 0.30425 at 1 spp and 0.23175 at 4 spp. Resetting the learned state increased its errors to 0.51519 and 0.49719. The hybrid improved normalized log-RGB error over the learned-state pilot on 21 of 22 sequences at 1 spp and all 22 at 4 spp. Its patch changes were more sensitive to the noisy draw at both budgets. The hybrid's internal spatial-versus-history blend assigned mean weights of 0.99857 and 0.99790 to the slow history at 1 and 4 spp. The subsequent native noisy-input blend assigned mean weights of 0.00391 and 0.00515 to the current pixel. Neither pilot received the full DaND training schedule. The 16-scene test suite remains available for final evaluation.

## Next quality experiment

Keep the analytical estimate as a fixed control. Have the small CNN predict edge-aware interpolation weights over nearby coarse history cells for each native pixel and a history-rejection weight. Give newly visible surfaces a local current-frame estimate. Preserve the averaged noisy Combined input and compare against fixed geometry-aware interpolation at the same native timing budget. Score false color crossing hair and silhouettes, signed response to moving shadows on stationary surfaces, and flicker between independent draws. This tests where learned decisions can add information beyond the analytical control.

## Reproduction and artifacts

The scripts run from the project root on the compute server. The canonical run directory is `~/Temporal-Denoiser/temporal_denoiser/runs/latency2ms_scout01/`. It holds both working checkpoints (`learned.pt` and `hybrid-tile.pt`), per-sequence `validation.json` and `history_flip.csv`, the gate diagnostic and the timing logs. The training code uses the existing paired cache and split. For an independent training repeat, copy the scripts into a fresh run directory. The programs use their own script directory for outputs.

[Models and native timing probe](latency_probe.py) · [Matched training](train_pilot.py) · [Validation and history ablations](validate_history.py) · [Standalone analytical timing](fixed_control.py)
