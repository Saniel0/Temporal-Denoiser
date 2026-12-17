# Results

| Looking for | Location |
|---|---|
| All 52 DaND and Rill comparisons | [Watch by scene and sample count](videos/README.md) |
| DaND base and final models | [Weight inventory](weights/README.md) |
| DaND and DaND-fast FP16 | [Full](../temporal_denoiser/runs/precision01/fp16.pt) · [Fast](../temporal_denoiser/runs/fast02/fp16.pt) |
| Rill models | [Six selections](weights/rill/selection.json) · [Two training initializers](weights/rill/initializers/selection.json) |
| Benchmark hardware and software | [System configuration](../README.md#benchmark-system) · [Verification and timing protocols](../docs/03_dataset_and_benchmark_design.md#benchmark-system) |
| Stability and lighting response | [How to read the scores](../docs/metrics/README.md) · [Per-scene scores](../rill/results/playback_metrics.csv) |
| Corrected measurements | [Rill reports](../rill/results/README.md) · [Capture changes](../rill/docs/archives.md) |
| Historical eight-baseline evaluation | [CSV](baseline_benchmark.csv) · [JSON](baseline_benchmark.json) · [Figures](figures/) |
| Viewing and generating video | [Screening room guide](../rill/release.md) |

## Compute server layout

Under `results/videos/`, the standard ten-panel clips live in `dand/`. The four-panel DaND comparisons with Compact 792 live in `hybrid2ms01/memory_comparison/`. In `rill_final/`, each full scene shows the noisy input, NRD ReLAX, Glint, DLSS RR and the reference. The four native detail shots compare all six Rill finalists with both controls. Earlier Rill previews live in `rill/`. Older Git revisions contain a subset of superseded video files that used the top-level directory and different scene numbers.

The [paired 1 and 4 spp reel](../docs/media/dand-comparison.mp4), [OIDN comparison](../docs/media/oidn.mp4), earlier DaND reel, DaND-fast reel and four Rill comparisons are in [the GitHub gallery](../docs/media/). The [metric guide](../docs/metrics/README.md#individual-clips) links to the individual previews. The 32 Compact 792 videos and working caches stay on the compute host. [Rill manifest](../rill/results/screening.js) · [DaND manifest](../rill/results/dand.js)
