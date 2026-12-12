# DaND and DaND-fast

This directory contains the recurrent PyTorch model, both training stages, the Cycles input adapter, evaluation scripts and run records. DaND is the validation-selected full-model fine-tune. DaND-fast is the selected fast02 student. Run commands from the repository root.

| Location | Contents |
|---|---|
| [model](model/) | Temporal filter, spatial prior, training loss and licenses |
| [inference.py](inference.py) and [data](data/) | Sequence inference, Cycles pass conversion and clip preparation |
| [scripts](scripts/) | Training, verification, export and benchmark tools |
| [runs](runs/) | Selected run configurations, data splits, validation history and diagnostics. Working checkpoints and native preview videos live here on the compute server. |
| `cache/` | Server-side derived crops and probes |
| [Release weights](../results/weights/) | Frozen base and fine-tuned model |

### Training history

The `run01` pilot supplied the temporal weights. The `hybrid` initialization combined them with the pretrained OIDN spatial branch. The first joint training run, `long01`, produced the frozen base at step 2,750. The second stage, `full_temporal01`, trained all 4,299,902 parameters with paired noisy inputs. Update 2,800 had the best held-out score (0.964516) across 3,600 updates. [First-stage training](docs/04_model_and_training.md) · [Temporal fine-tuning](docs/05_paired_temporal_experiment.md)

### Precision and inference speed

| Experiment | Finding |
|---|---|
| [Weight precision and RR inputs](docs/precision01/) | FP16 roughly halved release weight storage. The retired 5.04 MB FP8 and INT8 packs used FP16 convolutions on the 3090 and gave no speedup. The report maps each model input to the corresponding RR guide. |
| [Same-network FP16 deployment](runs/fp16_speed01/) and [spatial profiling](runs/fp16_speed02/) | Folding the spatial decoder gave 46.75 ms median at native 1080p. Subsequent filter and layout trials saved about 0.5 ms. Full-resolution convolutions dominated runtime. |
| [DaND-fast student selection](runs/fast02/) | The third-resolution spatial prior retained the best mean test HDR-FLIP of the three sub-10 ms p95 students. Its 3,857,777 parameters include a fine-tuned spatial prior inherited from the release. |
| [ReLAX-inspired hybrid](runs/hybrid2ms01/final_report.md) | The selected 45,762-parameter compact792 measured 1.77 ms GPU p95 at native 1080p on the RTX 3090. The report includes the weights, the 16-scene comparison and the server video locations. |
| [Native-resolution students](runs/fast_native02/) | Two full-resolution DaND students trained for edge reconstruction and firefly suppression. Includes the original Stage 4 metrics at 1 and 4 spp and native 1080p timings. |
| [Archived guided and INT8 research](runs/fast_guided01/) | Selected checkpoints, mixed-precision and spatial-density results, and the remaining evaluation gaps. Fast02 remains the realtime baseline. |
| [Native baseline measurements and videos](runs/fast02/native_comparison.md) | Matched scene 15 and 16 timings cover 1 and 4 spp. The report also identifies the full-resolution comparison videos on the compute server. |

### Inference

```python
from temporal_denoiser.inference import Stage4Denoiser

denoiser = Stage4Denoiser("temporal_denoiser/runs/precision01/fp16.pt", device="cuda")
output = denoiser.denoise_sequence(sequence)
```

The standard comparisons use the [FP16 DaND release](runs/precision01/) and the [FP16 DaND-fast checkpoint](runs/fast02/). Both retain FP32 recurrent HDR history on CUDA.

Supply linear HDR `color`, `albedo` and world-space `normal` with shape `[T,H,W,3]`, scalar `depth` and `roughness` with shape `[T,H,W]`, and backward pixel-space `motion_vectors` with shape `[T,H,W,2]`. Each call starts a new sequence. For streaming inference, call the underlying model frame by frame and carry its returned state. [Pass conventions](../docs/ARCHITECTURE_AND_HANDOFF.md)

To check the release locally, run `python -m temporal_denoiser.scripts.verify_stage4 --device cpu --weights results/weights/temporal_finetuned.ckpt` in the project environment.

Both released checkpoints passed the recurrent HDR scaling and black-frame checks on CPU and CUDA. The fine-tune also passed them on Apple Silicon MPS. Its ONNX export matched PyTorch for both RGB and history over four consecutive frames at 64 × 80 and 57 × 91 on ONNX Runtime CPU.
