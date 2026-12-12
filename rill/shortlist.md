# Which Rill model fits the frame budget?

Updated 12 December 2026 after the Wick run. [Full budget table](results/by_budget.csv) · [Per-scene scores](results/repaired/latest.csv) · [Viewer](compare.html#rims/glint/lattice) · [Research log](../docs/04_rill_research_log.md)

**Start with Glint for motion or Lattice for sharper edges.** Glint is the best balance I found for a fast renderer. Lattice resolves a stronger single-pixel step and sharper glass at an extra 1.14 ms median. The tradeoff is more shimmer. For shots dominated by thin light sources, inspect Wick. None matches RR across the hard scenes.

## Current picks by time

These are cumulative budgets. A faster model can retain the recommendation when spending more buys little. Measurements use 1 spp, native 1920 × 1080 on the [250 W RTX 3090 with the FP32 accumulation unlock](../README.md#benchmark-system) and optional FP16 TensorRT. Each column gives the maximum of the two measured clip statistics, Gallery and Lightwell. The p95 determines eligibility using unrounded values. Rankings are judgments about clean motion, grain, edge contrast, missing edges and trails, with little weight on matching the instantaneous brightness of a moving light. They are separate from training checkpoint selection.

| Budget | Recommended starting point | p50 ms | p95 ms | Why choose it | What to watch |
|---|---|---:|---:|---|---|
| ≤3 ms | [Reveal](results/reveal/latency.json) | 2.748 | 2.780 | Strongest medium contrast of the three that fit | Soft edges. No common native motion measurement for this early checkpoint. |
| ≤3.5 ms | [Glaze](compare.html#rims/glaze/veil) | 3.375 | 3.416 | Quiet moving rims. Veil is an alternative for strand detail and color. | Less separation on the ring than Veil. |
| ≤4 ms | [Glint](compare.html#rims/glint/ochre) | 3.927 | 3.995 | Cleaner motion than Ochre at similar cost. Usable glass contrast. | Very little timing margin. Fine strands and neon gaps suffer. |
| ≤5 ms | [Tint](compare.html#glassrings/tint/glint) | 3.957 | 4.019 | Cleaner, stronger moving steps than Glint on the long pan. | Brightness bias in the bell. Prefer Glint for glass or general illumination. |
| ≤6 ms | [Lattice](compare.html#glassrings/lattice/glint) | 5.067 | 5.111 | Sharper rings, stronger glass and less neon halo than Glint. | More random variation on moving edges. |
| ≤8 ms | [Lattice](compare.html#rims/lattice/sieve) | 5.067 | 5.111 | Keeps more stability than Sieve. Vault is a quieter but softer alternative within 6–8 ms. | [Sieve](compare.html#glassrings/sieve/fresco) at 7.046 ms p95 gives the strongest step if shimmer is acceptable. |
| ≤10 ms | [Gauze](compare.html#wall_left/gauze/lattice) for steady lighting and walls | 8.867 | 9.013 | Quieter walls and less wander than Lattice. Accepts lighting lag. | Loses more edges and softens glass. Keep Glint or Lattice as the general choice. |
| Above the limit | [Atrium](compare.html#glassrings/atrium/fresco) | 12.033 | 12.243 | Native outer layers, low mirror residue, narrower steps. | Strong bias and missing strands. Research only. |
| Unrestricted | [Fresco](compare.html#glassrings/fresco/sieve) | 25.878 | 26.859 | Best motion reference in the large model trials. | Missed edges, grain on strands, excessive cost. Research only. |

**For the blue neon sign and Medusae**, [Wick versus Gauze](compare.html#wall_middle/wick/gauze) is the important exception. At 8.879 / 9.033 ms, Wick recovers the small signs and [more strands](compare.html#study16/wick/gauze). It increases small-sign noise and loses glass detail. [Linen](compare.html#rims/linen/gauze) runs at 8.925 / 9.021 ms and tracks rings well, but shows too much variation on quiet areas.

## What separates the picks?

| Method | Central step ↑ | Lost ↓ | Wander px ↓ | 1080p random rim RMS ↓ | 1080p glass fine ↑ | 1080p thread and lace fine ↑ |
|---|---:|---:|---:|---:|---:|---:|
| DLSS RR | .683 | 3.4% | .239 | .0225 | .850 | .687 |
| NRD ReLAX | .899 | 11.5% | .298 | .0188 | .854 | .727 |
| Glint | .525 | 14.4% | .356 | .0299 | .609 | .299 |
| Tint | .554 | 13.2% | .352 | .0296 | .565 | .315 |
| Lattice | .625 | 13.2% | .369 | .0323 | .649 | .337 |
| Sieve | .715 | 11.6% | .380 | .0375 | .678 | .358 |
| Gauze | .495 | 17.2% | .337 | .0301 | .454 | .440 |
| Wick | .481 | 14.2% | .348 | .0327 | .401 | .501 |
| Fresco | .551 | 19.0% | .327 | .0305 | .655 | .284 |

The first three columns use the 512 × 512 long pan and [edge profiles](docs/edges.md). A lost step cannot contribute to measured wander. Higher contrast can coexist with shimmer or overshoot. Random rim RMS uses two independent paths over eight tracked frames at 1080p. It omits errors common to both draws. Glass and thread detail are from the same native renders across all 60 candidates and both controls, using frame 79 after 12 input frames. The native thread mask includes glowing lace. See [filaments separately](docs/strands.md) and [walls and neon](docs/walls.md). These are diagnostic results from repeated inspection of the same scenes. A new blind suite would be needed for an unbiased final claim.

## Deployment and updates

The [six finalists](release.md) load from `results/weights/rill/<name>.pt`. Earlier experiments use `rill/work/<name>.pt` on the server. [PyTorch example](README.md#run-a-model). Engine timings include the resident-input model and recurrent update. Rendering, application integration and transfers are outside the measurement. The native Rill graph uses standard PyTorch operations. Eager FP16 PyTorch medians are 8.17–8.29 ms for Glint, 10.19–10.31 ms for Lattice and 18.57–18.73 ms for Gauze. No INT8 timings are inferred. RR's earlier [9.32–9.74 ms](../temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) used different windows and warm-up.

After new runs, merge the corrected suite and rebuild the [comparison table](reports/by_budget.py). The CSV records the first budget each model fits. It includes 75 Rill models and two controls. The 73 Rill models with both verified engine timings are eligible. Ripple and Bezel failed engine agreement. Blank fields mean no comparable measurement. The wide table only uses the common native renders. Update the shortlist by reviewing motion in the viewer as well as reading the table.

```bash
python -m rill.reports.repaired_scores --latest
python -m rill.reports.by_budget
python -m rill.reports.check_viewer
node rill/check_light.js
```
