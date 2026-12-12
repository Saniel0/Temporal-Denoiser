# Asset cleanup and capture provenance

12 December 2026

The active dataset accepts original project geometry and assets with an unrestricted reuse permission. It retains [Spot by Keenan Crane](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/#spot), whose creator permits any use, and CC0 materials including [Poly Haven HDR environments](https://polyhaven.com/license). For this dataset the filter also excludes assets requiring attribution. See [third-party notices](../THIRD_PARTY_NOTICES.md) for historical sources.

## Training

The original 286 sequence recipes use seeds 70000 + 173 × ID. The sidecars did not record individual mesh choices. We replayed the scene builder up to mesh selection with all the original assets present. We also checked the production scene metadata and verified the capture signatures against the original manifest before moving any archive. Sequences where the optional sculpt was skipped contain no sculpt and remain eligible.

| Removed source | Training | Validation |
|---|---:|---:|
| Stanford Bunny | 8 | 0 |
| Armadillo | 14 | 3 |
| Max Planck | 13 | 1 |
| Nefertiti | 19 | 1 |
| Coffee Maker | 6 | 2 |
| **Total** | **60** | **7** |

The [retired IDs](../src/rendering/training_exclusions.json) leave gaps. Keep these numbers stable. The [main split](../temporal_denoiser/data/active_split.json) has 204 training and 15 validation sequences. The [extended split](../rill/luminous_split.json) adds six training sequences. No sample changed partitions. All portrait training examples were removed. The main set therefore loses its dedicated portrait coverage.

The rigid supplement retains 13 training and three validation clips. Removed sources were 010, 186, 208 and 274. The remaining clips preserve the original ray seed slots. The 20 procedural glass clips are unchanged. Six historical validation lineups were rendered again at 1 and 4 spp using the retained validation set. Archived training run splits and score tables document earlier experiments. Current loaders use the active splits. Rebuild any external RAM banks or paired crops from the current archive before training.

## Test scenes

| Stable ID | New asset | Behavior preserved |
|---|---|---|
| 08 | Closed, fluted amber trefoil | Variable thickness and path length in a moving backlight with the original jade and rose spheres |
| 11 | 5,248 tapered procedural strands organized in 64 locks | Anisotropic highlights, self-occlusion, wind and per-control-point motion |
| 12 | Closed parametric portrait with sculpted eyelids, lips and surface relief | Dermal scattering and a sweeping rim light. The stylized surface no longer tests scan-specific pores and textures. |

The archive identifiers remain stable for the viewer. [Geometry source](../src/rendering/clean_geometry.py) generates the assets independently of the training set. Each capture has 120 frames at 512 × 512 with 1,024-spp multijitter references accumulated in 256-spp chunks. Training and validation never consume these captures.

Use [the release guide](../rill/release.md#reproduce-the-release) to rebuild the collections. The [inventory](../rill/results/dataset_manifest.json) records input hashes and capture signatures. The [DaND](../rill/results/dand.js) and [Rill](../rill/results/screening.js) manifests identify the videos. The [playback metrics](../rill/results/playback_metrics.csv) use the current 32 ten-panel videos.

## What changed for the models

The existing weights, frozen parents and teachers retain their original training provenance. Removing files cannot undo what a model learned. Training a model exclusively from the filtered corpus requires new training, including any learned initializers and teachers, or independently cleared sources. Historical comparison tables, including the original eight-baseline evaluation and the 77-method Rill study, describe the earlier captures. Do not mix those results with new measurements for the three changed scenes.

## Verification and history

The three replacements produced 360 new frames, six DaND comparisons, six Compact 792 comparisons and three Rill grids. The gallery reels and crop sheets were rebuilt from the new captures. Recomputing all 288 playback measurements gave DaND quiet-region errors of 2.012 at 1 spp and 1.673 at 4 spp. DaND still beat NPPD-Small on 14 of 16 scenes at each sample count.

The original mesh files and raw training archives were never checked into this history. The local release branch replaces 26 old media objects across 18 paths in its first 26 commits. Older commits retain their original code, run records and manifests for provenance, so their recorded checksums can disagree with the replacement media. Use the current revision for matching sources, manifests and videos.
