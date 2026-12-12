# Results

| Looking for | Location |
|---|---|
| DaND base and final models | [Weight inventory](weights/README.md) |
| DaND and DaND-fast FP16 | [Full](../temporal_denoiser/runs/precision01/fp16.pt) · [Fast](../temporal_denoiser/runs/fast02/fp16.pt) |
| Rill models | [Six selections](weights/rill/selection.json) · [Two training initializers](weights/rill/initializers/selection.json) |
| Corrected measurements | [Rill reports](../rill/results/README.md) · [Capture changes](../rill/docs/archives.md) |
| Historical eight-baseline evaluation | [CSV](baseline_benchmark.csv) · [JSON](baseline_benchmark.json) · [Figures](figures/) |
| Viewing and generating video | [Screening room guide](../rill/release.md) |

## Compute server layout

Under `results/videos/`, the standard ten-panel clips live in `dand/`. The four-panel DaND comparisons with Compact 792 live in `hybrid2ms01/memory_comparison/`. Use `rill_final/` for the six Rill finalists and two controls, including the full sequences and four native detail shots. Earlier Rill previews live in `rill/`. Older Git revisions contain a subset of superseded video files that used the top-level directory and different scene numbers.

The DaND reel, four multi-model clips, three animations and three matched screenshots are published in [the GitHub gallery](../docs/media/). The 84 source videos and caches stay on the compute host. [Rill manifest](../rill/results/screening.js) · [DaND manifest](../rill/results/dand.js)
