# Reading the measurements

Start with the [budget shortlist](../shortlist.md), [experiment register](../experiments.md) and [lessons](../lessons.md). A model's directory contains measurements for that experiment. The historical records cover different versions of the suite, windows and validation objectives.

| Question | Primary record | Interpretation |
|---|---|---|
| How fast is each model? | [by_budget.csv](by_budget.csv) | Slower of two 1080p clips. A blank engine time is ineligible for selection |
| What did the 16-scene suite show before the [asset cleanup](../../docs/05_asset_cleanup.md)? | [Per scene](repaired/latest.csv) · [Means](repaired/latest_means.csv) | 75 Rill models and two controls, evaluating the first independent ray |
| Which errors moved with the surface? | [Profile study](../docs/edges.md) · [Velocity](velocity/) | Compare losses alongside width and wander on visible steps |
| Which details survive at 1080p? | [Shared native cohort](native_larger/) · [Thin structures](../docs/strands.md) | Matched viewpoints and limited history. The full playback starts earlier |
| Why does a model look stable? | [Lighting probes](../docs/lighting.md) · [Response tables](response/) | Separate independent-path noise from response to a changing light |
| What changed in the data? | [Inventory](dataset_manifest.json) · [Training migration](train_migration.csv) · [Recaptures](repaired/changes.csv) | Seeds, partitions, archive signatures, asset hashes and repair evidence |
| How stable is DaND in playback? | [Playback data](playback_metrics.csv) · [Method](../docs/playback.md) | Quiet-region change across 16 scenes and the first Lightwell transition |
| Which media is current? | [Rill](screening.js) · [DaND](dand.js) | Verified server files and method layout. The [GitHub comparisons](../../docs/media/) are derived from these masters |

Older `comparison.csv`, `means.csv` and per-run test scores remain for historical comparisons. Regenerate the summary views from the repository root with `python -m rill.reports.by_budget` and `python -m rill.reports.experiment_index`. The [release guide](../release.md) covers the evaluation cache and media.
