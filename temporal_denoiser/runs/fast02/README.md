# Fast FP16 temporal denoisers

The third-resolution prior (fast02) had the lowest mean test HDR-FLIP among the students that stayed under 10 ms at the native 1080p 95th percentile. Each student checkpoint was frozen by validation before the six-scene comparison. The narrow half-resolution prior ranked first on the release-style validation score. At 1920 × 1080, fast02 runs the spatial prior at 640 × 360 and reconstructs and reprojects history at native resolution. It accepts the release’s six input passes and produces the same full-resolution RGB and 11-channel recurrent state. The NVIDIA engine is an optional deployment of the portable ONNX graph. [Selected FP16 checkpoint](../fast02/fp16.pt) · [Dynamic ONNX export](../fast02/fp16.onnx) · [PyTorch network](../../model/fast_temporal.py)

## Native 1920 × 1080 latency

The 250 W RTX 3090 processed the same 12 native scene 16 frames at 4 spp. One warm-up pass preceded eight measured passes per model. The runners alternated positions, each with its own history. CUDA events include GPU packing, denoising and recurrent updates. Scene rendering, uploads, downloads and the game integration are outside the timing. [Individual timings](native1080.csv) · [Timing harness](../fp16_speed02/stream_latency.py)

| Model | Parameters | TensorRT median | TensorRT p95 | Frames ≥10 ms out of 96 | Eager PyTorch median |
|---|---:|---:|---:|---:|---:|
| FP16 release | 4,299,902 | 46.31 ms | 49.36 ms | 96 | 109.79 ms¹ |
| Quarter-resolution prior | 3,857,675 | 6.24 ms | 8.63 ms | 2 | 12.39 ms |
| Third-resolution prior | 3,857,777 | 7.84 ms | 8.19 ms | 0 | 17.11 ms |
| Narrow half-resolution prior | 1,935,057 | 9.16 ms | 9.51 ms | 0 | 24.07 ms |

¹ The eager release figure comes from the earlier native scene 16 run. The release TensorRT figure is the freshly timed control. The separate eager/engine comparison checks each compiled student's recurrent outputs against that student's PyTorch implementation on the same native clip. [Eager release timing](../fp16_speed01/native1080.csv) · [Student runtime parity](native_parity.csv)

After retiring the other students, a repeat on the same 12-frame clip measured fast02 alone for 48 frames per backend. TensorRT took 6.86 ms median and 6.90 ms p95. Eager PyTorch took 16.69 ms median. Their mean absolute log-RGB difference was 0.000382 and their mean absolute difference in frame-to-frame log-RGB change was 0.000414. The table above uses the separate interleaved model comparison. [Repeat measurements](native_parity_repeat.csv) · [Verification script](native_parity.py)

### One sample per pixel

On 12 December 2026 we measured the two released models directly at 1 spp on the [250 W RTX 3090](../../../README.md#benchmark-system). Each number below is a CUDA event time for one full 1920 × 1080 denoising step with resident inputs, including packing and the history update. Rendering, transfers and presentation are separate.

| Scene | DaND median | DaND p95 | DaND-fast median | DaND-fast p95 |
|---|---:|---:|---:|---:|
| 13 · Kinetic Mirror Gallery | 41.89 ms | 48.04 ms | 7.11 ms | 7.60 ms |
| 14 · Chromatic Lightwell | 43.77 ms | 50.74 ms | 7.33 ms | 7.82 ms |

Full DaND exceeded the 33.33 ms frame budget for 30 fps in all 96 measurements. DaND-fast stayed below 16.67 ms for all 96, leaving some time for the rest of the renderer at 60 fps. These short clips give a latency check. They cannot establish an end-to-end frame rate. The four-engine 4-spp run above used a different mix of engines and frames, so the timing difference between runs cannot be attributed to sample count.

[Individual measurements](dand_1spp.csv) use `folded-1080` for DaND and `fast02` for DaND-fast. The [native clip generator](../hybrid2ms01/native_clip.py) rendered poses 48–59. We selected the first independent ray and packed it with the five guides as contiguous FP32. The [timing harness](../fp16_speed02/stream_latency.py) ran one warm-up and four measured passes per model per scene. It balanced the engine order and cleared the history at each pass.

<details>
<summary>Reproduce the 1-spp latency check</summary>

Build the two TensorRT engines first. From the project root on the benchmark machine, use the same Python environment as the 4-spp measurements.

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
from temporal_denoiser.runs.fp16_speed01.native_probe import KEYS

for scene in ("13_kinetic_mirror_gallery", "14_chromatic_lightwell"):
    with TemporaryDirectory() as work:
        clip = Path(work) / "clip.npz"
        data = Path(work) / "one.npy"
        subprocess.run([sys.executable, "-m", "temporal_denoiser.runs.hybrid2ms01.native_clip",
                        str(clip), "--scene", scene], check=True)
        with np.load(clip) as archive:
            arrays = [archive["samples_4spp"][:, 0]]
            for key in KEYS[1:]:
                x = archive[key]
                arrays.append(x[..., None] if x.ndim == 3 else x)
            np.save(data, np.concatenate(arrays, axis=-1, dtype="f4"))
        subprocess.run([sys.executable, "-m", "temporal_denoiser.runs.fp16_speed02.stream_latency",
                        "--engines", "results/cache/fp16_speed01/folded-1080.plan",
                        "results/cache/fast02/fast02.plan", "--frames", str(data),
                        "--output", f"{scene}_1spp.csv"], check=True)
PY
```

The published CSV combines the two files with the scene name as the first column.

</details>

## Held-out test scenes

Each row averages six scenes at both 1 and 4 spp, giving each scene and budget equal weight. The 512 × 512 test sequences contain 120 frames with 1,024-spp references. HDR-FLIP samples every sixteenth frame. Log-RGB error, motion-compensated temporal error and second-order flicker error use the full sequences. Lower values are better. The native timing clip has no high-spp reference. [Per-scene scores](quality.csv) · [Evaluation script](evaluate.py)

| Model | HDR-FLIP | Log-L1 | tWarp_gt | tFlicker |
|---|---:|---:|---:|---:|
| FP16 release | 0.13665 | 0.01693 | 0.01629 | 0.03248 |
| Quarter-resolution prior | 0.15959 | 0.02370 | 0.01666 | 0.03298 |
| Third-resolution prior | 0.14107 | 0.02018 | 0.01657 | 0.03312 |
| Narrow half-resolution prior | 0.17048 | 0.02069 | 0.01657 | 0.03311 |

At 1 spp, fast02 mean HDR-FLIP was 2.4% lower than the release. At 4 spp it was 10.4% higher.

Percentage changes in fast02 error relative to the FP16 release, using the mean of both budgets within each scene.

| Scene | HDR-FLIP | Log-L1 | tWarp_gt | tFlicker |
|---|---:|---:|---:|---:|
| 03 Moving-light shadows | +13.3% | +14.7% | -1.4% | -1.1% |
| 04 Glossy reflections | +36.2% | +45.9% | +3.3% | +3.1% |
| 12 Volumetric light | -4.6% | +9.2% | +1.7% | +0.2% |
| 13 Moving hair | -3.1% | +17.8% | +3.8% | +8.4% |
| 15 Kinetic mirror gallery | +18.3% | +34.2% | +2.0% | +5.0% |
| 16 Chromatic lightwell | -10.7% | -1.1% | +0.8% | +0.5% |

## Training and temporal stability

Every update used a 16-frame training window, two disjoint noisy realizations at the same sample budget and the 1,024-spp reference. Two crops per sequence covered all 264 training IDs. Budgets were 1, 2, 3 or 4 spp. The trainer imports the released fine-tune's loss and reads its original coefficients. These supervise log RGB, relative error, edges, motion-compensated changes, patch color, 1-/4-/8-frame patch changes and agreement of the two realizations' colors and changes. The high-change-region term enters checkpoint selection. It has zero training weight, as in the release. On one noisy view, the frozen FP16 release supplied an additional log-RGB loss (0.7) and gradient loss (0.2). Checkpoint selection within each architecture used the existing 22 held-out sequence IDs, with two noise views at 1 and 4 spp. [Trainer](../../scripts/train_fast_temporal.py) · [Release loss](../../scripts/train_full_temporal.py) · [Original coefficients](../full_temporal01/config.json)

The quarter-resolution student starts from the release's spatial weights and learns a small native reconstruction head. The third-resolution student starts from the quarter-resolution student's step 528 and adds a native 3 × 3 current-frame estimate and a learned change-dependent history gate. The half-resolution student starts from the third-resolution student's step 528. Calibration used 66 training sequences to retain half the intermediate channels within each of the nine spatial blocks and fit the outgoing convolutions by least squares. All three students fine-tuned their spatial weights. [Channel calibration](../../scripts/calibrate_narrow_prior.py)

Validation error increases relative to the FP16 release are the mean of the 1- and 4-spp ratios. The release's composite selection score equals 1 by construction. The lag metrics compare estimated changes with actual reference changes. A model can suppress noise across independent draws while responding too slowly to real changes.

| Model | Selected step / updates | Selection score | Warp | 1-frame lag | 4-frame lag | 8-frame lag | Paired change | High-change region |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quarter-resolution prior | 1056 / 1056 | 3.287 | +33.8% | +73.6% | +113.8% | +132.7% | -3.8% | +59.9% |
| Third-resolution prior | 792 / 1056 | 2.605 | +22.8% | +47.9% | +65.7% | +73.4% | -2.8% | +43.5% |
| Narrow half-resolution prior | 528 / 528 | 2.505 | +18.2% | +49.0% | +67.3% | +75.7% | +5.6% | +35.4% |

## Student selection and retained records

We kept `fast02` (step 792). The quarter-resolution `fast01` was fastest, but its mean test HDR-FLIP rose 16.8% over the FP16 release and its validation 8-frame lag error rose 132.7%. The narrow half-resolution `fast03` had the best validation composite, but its mean test HDR-FLIP rose 24.8% and it took 9.16 ms median. For `fast02`, the corresponding increases were 3.2% in test HDR-FLIP and 73.4% in validation 8-frame lag, at 7.84 ms median. The tables above preserve the comparison at the time of selection. [Retired student configurations, validation histories, portability results and hashes](retired_students.json) · [Prototype latency](prototype_latency.csv) · [Stride sweep](prototype_strides.csv)

The selected checkpoint and ONNX export contain all inference weights. To repeat training on the compute server, the quarter-resolution step-528 initializer is retained at `results/cache/fast02/start528.pt`. The trainer verifies the teacher and data split fingerprints. It uses the ground-truth temporal losses and teacher supervision described above.

```sh
.venv/bin/python -m temporal_denoiser.scripts.train_fast_temporal \
  --warm-start results/cache/fast02/start528.pt --stride 3 --local-detail \
  --steps 1056 --run results/cache/fast02_repeat
```

[Native scene 15 and 16 baseline timings, videos and parameter initialization](native_comparison.md) include both 1 and 4 spp. To repeat the held-out comparison of the retained models, run `python -m temporal_denoiser.runs.fast02.evaluate --output /tmp/fast02-quality.csv` in the server environment and supply a fresh output path.

## Running the selected model

From the repository root, the existing adapter accepts the same six input passes and the same camera-cut reset as the release.

```python
from temporal_denoiser.inference import Stage4Denoiser

denoiser = Stage4Denoiser("temporal_denoiser/runs/fast02/fp16.pt", device="cuda")
output = denoiser.denoise_sequence(sequence)
```

The measured server engine is `results/cache/fast02/fast02.plan`. Load it with `TensorRTFrame` for GPU-resident batch-one 1080p input. Rebuild on other NVIDIA GPU/runtime combinations using the existing TensorRT builder. CPU and MPS PyTorch use the portable weights in float32 arithmetic. CUDA PyTorch uses FP16 convolutions. Each student's ONNX export passed recurrent CPU Runtime checks on even and odd dimensions. CPU PyTorch, native Apple MPS and ONNX Runtime were also compared on eight-frame sequences with batch sizes 1 and 2, a black frame, and a history reset. ROCm hardware was unavailable. [Selected backend checks](../fast02/portability.csv) · [TensorRT builder and runtime](../../scripts/tensorrt_stage4.py)

```sh
PYTHONPATH=results/cache/fp16_speed01/runtime:. .venv/bin/python -m temporal_denoiser.scripts.tensorrt_stage4 \
  --onnx temporal_denoiser/runs/fast02/fp16.onnx --fixed-size 1080 1920 \
  --output results/cache/fast02/rebuilt-1080.plan
```

The training corpus and test archives were read-only throughout the experiment. The FP16 teacher SHA-256 is `37b7ca6aea96003904438be12fb5ade660a528e5638c2293df8ba5082f189c21` and the FP32 release SHA-256 is `94f60a6e466ebb29940c207a32313c75d106491cdc778b6164f4f63100adc6ce`. The selected student's FP16 pack SHA-256 is `b8a7974d0f19bbd2926db1d91d8dd424850d52012094fea0387a1142d07dc477`.
