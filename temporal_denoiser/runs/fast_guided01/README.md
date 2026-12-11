# Guided reconstruction and mixed-precision spatial inference

The earlier native-resolution students sharpened object boundaries but lost whole-image fidelity to fast02. This experiment keeps the 3.85-million-parameter spatial prior and tests two ways to recover detail. [Earlier native students](../fast_native02/)

## Archived outcome

Fast02 remains the realtime choice. The wider native student reduced boundary error by 25% at 1 spp and 30% at 4 spp, but lost to fast02 on HDR-FLIP in every one of the 32 held-out cases. Keeping the original spatial weights improved validation fidelity. The guided model took 12.50 ms at 1080p, and the two-fifths model's 1080p timing was still outstanding when this research stopped. Neither later model completed the 16-scene Stage 4 benchmark. [Original 11-metric comparison](../fast_native02/official_metrics.csv) · [Native edge and flash measurements](../fast_native02/artifact_metrics.csv)

| Retained model | Reason to retain it | Reusable artifact |
|---|---|---|
| Compact native | Full-resolution prior at 8.37 ms median, with 19% / 24% less boundary error than fast02 at 1 / 4 spp | [PyTorch checkpoint](../fast_native02/illumination.pt) |
| Wider native | Lowest mean object-boundary error of the two native students at both sample budgets | [PyTorch checkpoint](../fast_native_wide02/fp16.pt) |
| Guided FP16 | Best selected guided checkpoint at step 792. Preserves every fast02 parameter and adds 17,356 learned parameters | [PyTorch checkpoint](fp16.pt) |
| Two-fifths encoder INT8 | Denser inherited spatial prior with validation log-RGB and flicker error below fast02 at both budgets. Nine spatial encoder convolutions have explicit INT8 inputs and weights | [Calibrated ONNX graph](../fast_fractional01/two-fifths-encoder.onnx) · [Calibration record](../fast_fractional01/two-fifths-encoder.json) |

The archive contains one primary artifact per research model. Initializers, intermediate checkpoints, alternate precision graphs, hardware-specific plans and temporary caches were retired after extracting the measurements. The half-resolution FP16 pilot uses the fast02 weights with `spatial_stride=2`. The two-fifths FP16 precursor uses the fast02 weights with `architecture="fast_fractional_v1"` and `spatial_stride=2.5`. Both can be reconstructed from a copy of the baseline pack. [Paths and SHA-256 digests](retained_models.json) · [Earlier pilot selections](../fast_native02/pilot_selection.csv)

From the repository root, load any of the three retained PyTorch packs with the normal sequence adapter. The calibrated ONNX graph accepts a native-resolution FP32 frame with 13 channels and an FP32 history with 11 channels. Start each sequence with zero history, then pass the returned history into the next call. [Input pass order](../../inference.py) · [Two-fifths inference](../fast_fractional01/)

```python
from temporal_denoiser.inference import Stage4Denoiser

guided = Stage4Denoiser("temporal_denoiser/runs/fast_guided01/fp16.pt", device="cuda")
denoised = guided.denoise_sequence(sequence)
```

## What changed with precision and spatial sampling

These are mean errors on the 22 validation sequences. Each sequence used the same 16-frame crop and the same rays at each sample budget. Log-L1 uses linear HDR mapped through log1p. tFlicker measures the error in the second temporal difference of log RGB. Lower is better for both. [Fast02 precision and density trials](anchor_precision_validation.csv) · [Guided trials](precision_validation.csv) · [Two-fifths trials](../fast_fractional01/precision_validation.csv)

| Model | Log-L1, 1 / 4 spp | tFlicker, 1 / 4 spp |
|---|---:|---:|
| Fast02 FP16 | 0.03621 / 0.03403 | 0.05550 / 0.05385 |
| Fast02, 16 spatial convolutions INT8 | 0.04273 / 0.03914 | 0.05670 / 0.05493 |
| Fast02, encoder INT8 | 0.03651 / 0.03428 | 0.05561 / 0.05394 |
| Half-resolution FP16 | 0.03148 / 0.02901 | 0.05033 / 0.04841 |
| Half-resolution, 16 spatial convolutions INT8 | 0.03700 / 0.03325 | 0.05179 / 0.04965 |
| Two-fifths FP16 | 0.03312 / 0.03114 | 0.05341 / 0.05141 |
| Two-fifths, encoder INT8 | 0.03322 / 0.03128 | 0.05346 / 0.05147 |
| Guided FP16 | 0.03447 / 0.03183 | 0.05323 / 0.05024 |
| Guided, encoder and reconstruction INT8 | 0.03481 / 0.03213 | 0.05334 / 0.05037 |
| Guided, 21 convolutions INT8 | 0.04061 / 0.03664 | 0.05444 / 0.05137 |

Channel equalization on the broadly quantized fast02 model gave Log-L1 of 0.04274 / 0.03911. The encoder-only profile preserved substantially more fidelity at both budgets. On the separate paired-noise validation, the selected guided checkpoint reduced the positive flash tail by 15.2% / 17.6% and contrast-edge error by 6.3% / 7.8% relative to fast02. Its independent-draw patch-change error rose 3.1% / 3.0%. The contrast-edge and flash improvements therefore cover a different aspect of temporal stability from patch brightness. [Equalization trials](equalized_validation.csv) · [Paired checkpoint selection](validation.jsonl) · [Selection coefficients](config.json)

## Measured 1080p latency

The RTX 3090 processed the same native 12-frame, 4-spp Chromatic Lightwell clip with independent histories and rotated engine order. Each row summarizes 96 warmed GPU-resident frame timings. Fast02 was remeasured in each experiment. [Precision and density timings](anchor_latency.csv) · [Guided timings](native_latency.csv) · [Compiled INT8 kernel evidence](int8_tactics.csv)

| Run | Model | Median | p95 |
|---|---|---:|---:|
| Spatial density | Fast02 FP16 | 7.85 ms | 8.82 ms |
| Spatial density | Fast02, 16 spatial convolutions INT8 | 7.16 ms | 7.90 ms |
| Spatial density | Half-resolution FP16 | 11.38 ms | 13.77 ms |
| Spatial density | Half-resolution, 16 spatial convolutions INT8 | 9.81 ms | 10.41 ms |
| Guided | Fast02 FP16 | 7.76 ms | 8.44 ms |
| Guided | Guided FP16 | 12.50 ms | 13.65 ms |
| Guided | Guided, 21 convolutions INT8 | 12.75 ms | 14.95 ms |

Quantizing the fast02 spatial convolutions saved 0.70 ms in the density trial, with a 15–18% increase in validation Log-L1. Broad INT8 gave the guided model a higher median latency than its FP16 engine. The guided encoder-only-plus-reconstruction profile reached validation, then its native engine build was stopped. Native latency and full-scene scores for that profile and for the two-fifths encoder graph remain unmeasured. [FP16 engine parity](fp16_parity.csv) · [Broad INT8 engine parity](int8_parity.csv)

## Guided reconstruction

A frozen fast02 instance computes its usual HDR image and 11-channel recurrent state. A separate network reads the image, accumulated radiance, material and geometry guides, history age and current brightness. A strided convolution reads native pixels, two further convolutions predict signed RGB corrections, and pixel shuffle returns them to the native grid. Most of the correction is shared across RGB. Subtracting 85% of the interpolated local average correction limits color and brightness drift across large regions. The recurrent state carries the original fast02 estimate. With the new head initialized to zero, the entire sequence reproduces fast02 exactly.

The head trains on paired 16-frame crops at 128 and 160 pixels with the 1,024-spp reference and a frozen DaND teacher. The selection rule uses the same fixed 22 validation IDs as the earlier runs and evaluates both sampling budgets. A checkpoint gets priority if normalized log-RGB, motion-compensated error, independent-draw patch-change error and bright-region error are all within 4% of fast02 at both budgets. The ranking within that group uses edges, flash tails and temporal errors. The test scenes are reserved for the final comparison. [Architecture](../../model/guided_detail.py) · [Training and selection](../../scripts/train_guided_detail.py)

## Denser spatial prior

The half-resolution trial runs the inherited spatial prior at 960 × 540 for a 1080p input. A second trial uses 768 × 432, compared with fast02's 640 × 360. Its area filter maps each group of five input pixels onto two equal-width cells by splitting the middle pixel equally between its neighbors. The filter applies independently in each dimension and replicates the edge of incomplete groups. The recurrent reconstruction still receives the native frame and guides. Both density trials reuse fast02's weights, which isolates the effect of spatial sampling. [Two-fifths area filter](../../model/fractional_prior.py)

## INT8 calibration

Each profile uses 256 recurrent crop frames from 32 training sequences, alternating 1 and 4 spp. The exporter inserts explicit ONNX QuantizeLinear and DequantizeLinear operations, with signed symmetric per-tensor activation scales and per-output-channel weight scales. TensorRT's layer inspector verifies the actual kernel and tensor types. The RGB output and recurrent HDR state stay in FP32. The pure-PyTorch FP16 pack and dynamic ONNX export are separate from the optional NVIDIA engine. [Calibration script](../../scripts/quantize_fast_onnx.py) · [Validation script](../../scripts/validate_quantization.py) · [NVIDIA explicit quantization](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)
