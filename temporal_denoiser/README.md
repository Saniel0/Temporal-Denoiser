# Temporal denoiser

This directory contains the recurrent PyTorch model, both training stages, the Cycles input adapter, evaluation scripts and run records. Run commands from the repository root.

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

### Inference

```python
from temporal_denoiser.inference import Stage4Denoiser

denoiser = Stage4Denoiser("results/weights/temporal_finetuned.ckpt", device="cpu")
output = denoiser.denoise_sequence(sequence)
```

Supply linear HDR `color`, `albedo` and world-space `normal` with shape `[T,H,W,3]`, scalar `depth` and `roughness` with shape `[T,H,W]`, and backward pixel-space `motion_vectors` with shape `[T,H,W,2]`. Each call starts a new sequence. For streaming inference, call the underlying model frame by frame and carry its returned state. [Pass conventions](../docs/ARCHITECTURE_AND_HANDOFF.md)

To check the release locally, run `python -m temporal_denoiser.scripts.verify_stage4 --device cpu --weights results/weights/temporal_finetuned.ckpt` in the project environment.

Both released checkpoints passed the recurrent HDR scaling and black-frame checks on CPU and CUDA. The fine-tune also passed them on Apple Silicon MPS. Its ONNX export matched PyTorch for both RGB and history over four consecutive frames at 64 × 80 and 57 × 91 on ONNX Runtime CPU.
