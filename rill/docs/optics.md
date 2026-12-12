# Full-resolution history, light and moving contours

The [next study](motion.md) tests the new glass renders, corrected training motion and a separate recurrent channel. The Lightwell viewer now uses a fresh matched native render of all six models. For the exact frame behind the original table below, use the first native sheet (local `rill/results/glaze/study14.png`). See the [archive audit](archives.md) before interpreting historical 16-scene means.

[Paving at 1080p](../compare.html#study15/veil/dlss-rr) · [Follow the blue reflection](../compare.html#alley/veil/dlss-rr) · [Moving rings](../compare.html#rims/veil/silk) · [Medusae at −2 EV](../compare.html#dim16/veil/dlss-rr) · [All runs](../results/comparison.csv)

**Start with Veil for detail.** It uses the same 176,032-parameter architecture as Recall. Training with moving contours and sparse transmitted light improves the pavement, the structure inside Medusae and the stability of moving rims. Silk is a follow-up for checking the tradeoff between edge stability and detail. Veil still loses contrast to RR and leaves grain at specular edges. Neither has closed the gap.

## Frosted glass in Chromatic Lightwell

[1080p crest](../compare.html#study14/veil/glaze) · [Stationary camera](../compare.html#hold/glaze/dlss-rr) · [Camera pan](../compare.html#pan/veil/dlss-rr) · [Sequence measurements](../results/glaze/glass.csv) · [Native measurements](../results/glaze/native14.csv)

**Veil remains the default.** Examine the second highlight around the crown and the long right edge. RR separates the two ridges. ReLAX preserves the outline with a few bright speckles. Veil and Glaze wash out the narrow ridge, lose the right edge and leave scattered pink noise near the upper left. Their predictions can be close to the right mean brightness while missing the shape.

| Model | Hold medium ↑ | Pan medium ↑ | Pan jitter ↓ | Pan lighting error ↓ | Native fine ↑ | Native medium ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Veil | .561 | .486 | .1091 | .0304 | .499 | .573 |
| Silk | .535 | .438 | .1088 | .0314 | .426 | .516 |
| Glaze | .590 | .529 | .1081 | .0302 | .480 | .570 |
| DLSS RR | .682 | .952 | .0952 | .0198 | .863 | .943 |
| ReLAX | .665 | .852 | .1142 | .0257 | .846 | .891 |

The [glass test](../studies/glass.py) uses the .105 roughness pass to identify the glass. The table covers pixels within two pixels of both glass and background, including the inside and outside of the contour. The CSV also separates the six-pixel inner rim and the interior at least nine pixels from the boundary. All masks are for evaluation only. At 512 × 512 the model runs for 120 frames with exposure for display and scoring derived from the full reference. Hold covers frames 16–55 with lighting motion. Pan covers 64–103. Jitter measures the mean absolute change in high-frequency log error after reprojection with valid flow. Lighting error uses the same calculation on a 9 × 9 mean. The reference accounts for real lighting changes. Both scores include alignment error at occlusions.

The 1080p columns use one frame, 79, after processing frames 68–79. The display crop starts at (581, 126). The measurement uses the full outline of 7,448 pixels and independent 64-spp estimates for the reference cross product. The fine and medium bands use the same pixel windows at both resolutions, so the sampled physical width changes. This still cannot establish native temporal performance.

### What the glass exposed

Over frames 72–79 at 512, the mean noisy RGB on the glass was (.258, .469, .774) against (.264, .473, .778) in the reference. The median channel was only .0186 against .317. The diffuse albedo was zero throughout, as expected for this material. Veil's synthetic curved films always supplied nonzero diffuse albedo. Glaze introduces beveled examples with zero diffuse albedo on 82% of the solids. The original ray samples, guides and reference remain intact.

[Silk](../results/silk/training.jsonl) and [Glaze](../results/glaze/training.jsonl) both continued Veil for 2,400 updates with seed 14933 and initial learning rate .00017. Validation selected steps 1,800 and 2,400 respectively. The bevel examples and a lower penalty on random disagreement changed together. Neither can be given sole credit for a gain. At 512 Glaze recovers 8.9% more medium contrast during the pan than Veil and reduces interior brightness bias from +.077 to +.035 in log units. At 1080p the interior bias drops from +.087 to +.051, but the outline contrast gain disappears.

* [Paving](../compare.html#glassalley/glaze/veil) retains 22 of 48 blue tiles in both models at frame 79. Pan [color error](../results/glaze/pavement.csv) changes from .329 to .325 stops.
* On the [ring pan](../compare.html#glassrings/glaze/veil), Glaze lowers [random RMS](../results/glaze/rings_pan.csv) from .0829 to .0637. Shared RMS rises from .1168 to .1193 and signed rim contrast falls from .293 to .266. The [four-frame reflection residue](../results/glaze/mirror.csv) worsens from .316 to .342.
* The [Medusae](../results/glaze/regions.csv) still bloom. Fine bell contrast falls from .152 to .143 and brightness bias rises from +.211 to +.218. These three follow-up checks use 512 × 512 data.

A useful next experiment would vary bevel training and the disagreement penalty independently, then test a learned full-resolution feature for the boundary of the front surface alongside a slower estimate of transmitted light. Keep the two measurements separate. Accept a change only if matched native motion preserves the rim as well as reducing random error. Recheck the paving hue and mirror trails before promoting a model.

## Overall performance

Mean over 16 full 120-frame stress scenes at 512 × 512 and 1 spp. Edge transfer measures the fraction of signed reference contrast. Pulse is the 95th percentile of residual changes on quiet, aligned 8 × 8 patches. The old-edge score uses eight scenes with enough disocclusion events. Lower pulse, warp error and old-edge residue are preferable. No single score captures visual sharpness.

| Model | Edge ↑ | Pulse ↓ | Warp ↓ | Old edge ↓ | GPU ms at 1080p |
|---|---:|---:|---:|---:|---:|
| Recall | .685 | .01927 | .02091 | .058 | 3.33–3.38 |
| Prism | .692 | .01885 | .02103 | .027 | 3.37–3.44 |
| Facet | .692 | .01883 | .02101 | .027 | 4.07–4.10 |
| Relit | .679 | .01695 | .02058 | .042 | 3.35–3.41 |
| Span | .680 | .01677 | .02054 | .045 | 3.63–3.68 |
| Relief | .678 | .01880 | .02086 | .034 | 3.39–3.43 |
| Glide | .674 | .01777 | .02063 | .036 | 3.40–3.48 |
| Veil | .689 | .01832 | .02069 | .061 | 3.33–3.41 |
| Arc | .689 | .01843 | .02067 | .055 | 3.76–3.77 |
| Silk | .680 | .01819 | .02062 | .065 | 3.42–3.48 |
| Glaze | .685 | .01831 | .02069 | .052 | 3.31–3.38 |
| DLSS RR | .773 | .01232 | .01929 | .032 | — |
| ReLAX | .726 | .02071 | .02159 | .109 | — |

[All runs](../results/comparison.csv) · [Veil timing](../results/veil/latency.json) · [Silk timing](../results/silk/latency.json) · [Glaze timing](../results/glaze/latency.json)

The time ranges give two clip medians, measured on the RTX 3090 with device-resident inputs and FP16 TensorRT. Veil's 95th percentiles are 3.47 ms and 3.44 ms. It still exceeds the 2–3 ms target. The pure PyTorch implementation takes 7.09–7.27 ms in eager FP16. The published timings cover engine execution, including the recurrent update. They do not predict the speed of a CPU or Blender integration.

The [light-step test](../results/veil/step.csv) is a useful check on the interpretation of the blue reflection. Veil responds to 82% of a sudden lighting step on the first frame and RR to 25%. In the [connected-stroke test](../results/strokes_optics.csv), Veil retains .0108 of a moving feature after removal, having only reproduced .0121 when it was visible. RR changes from .324 to .019. These responses suggest that stronger discrimination of coherent lighting changes is more valuable than a further global increase in memory weight.

## What moves on the rings

The [pan](../compare.html#rings/veil/nrd-relax) and [native motion view](../compare.html#rims/veil/nrd-relax) are useful together. The pan graph measures errors along the moving rings, including errors shared between two independent path draws. In the native test only the final frame has a clean reference. The difference between the two draws cancels the shared error. It measures the **random component** of jitter. The two resolutions use different exposure scales, warm-ups and track masks. Compare methods within a column.

| Model | Moving rim contrast ↑ | Jitter ↓ | Random RMS ↓ | Reflected contrast ↑ | Native random RMS ↓ |
|---|---:|---:|---:|---:|---:|
| Recall | .331 | .1081 | .1169 | .105 | .0410 |
| Relief | .264 | .1018 | .0866 | .146 | .0346 |
| Glide | .260 | .0971 | .0755 | .097 | .0290 |
| Veil | .293 | .0975 | .0829 | .141 | .0311 |
| Arc | .288 | .0968 | .0795 | .153 | .0305 |
| DLSS RR | .567 | .0768 | .0468 | .218 | .0225 |
| ReLAX | .435 | .0981 | .0533 | .013 | .0188 |

The first three columns cover [frames 73–85](../results/optics/rings_pan.csv) at 512, with 53,046 silhouette samples and 25,346 moving foreground tracks. Reflected contrast uses only static mirror interiors with changing structure during the [camera hold](../results/optics/rings_final.csv), frames 8–38. The last column uses [74,975 tracks at 1080p](../results/optics/native_rings.csv), frames 72–79, selected by geometry and motion alone. All numbers are at 1 spp.

Veil's aggregate pan jitter is close to ReLAX. Its random component is 55% higher and the actual moving rims are softer. Veil recovers considerably more structure inside the mirror, which explains how it can look sharper and less clean at the same time. Arc adds explicit motion features. Its [four-frame mirror residue](../results/arc/mirror.csv) improves to .284 from [Veil's .316](../results/veil/mirror.csv), but its reverse-time control is still .154 compared with RR at .054. Spatial spread can affect both scores.

### Silk versus Veil

The [separate comparison](../compare.html#rims/veil/silk) uses a fresh matched native render. At 1080p the [random component](../results/silk/native_rings.csv) drops 27% from .0310 to .0227. RR gives .0223 and ReLAX .0188. In the 512 pan, [jitter](../results/silk/rings_pan.csv) falls from .0975 to .0921 and random RMS from .0829 to .0541. But the shared RMS rises slightly from .1168 to .1202. Signed rim contrast falls 14% on the pan and 23% on the [camera hold](../results/silk/rings_final.csv). The [mirror residue](../results/silk/mirror.csv) rises from .316 to .434. This is a poor trade for reflective motion.

The [Medusae](../results/silk/native16.csv) show another cost. Bell bias increases from .246 to .299 while strand contrast drops from .482 to .414. Paving [medium contrast](../results/silk/native15.csv) falls from .222 to .193. In the [blue tile test](../results/silk/native_blue.csv) Silk still detects blue in 22 of 48 tiles. Each native run uses the same generation recipe, but fresh renders can vary slightly. Always compare methods on the same sheet.

## What survives in memory

The strongest evidence for retaining **full-resolution linear RGB** comes from changing Recall's state at inference. Before every reprojection, average a single group of channels over 2 × 2 pixels and bilinearly restore its size. Use the same input paths, guides, weights and other state. Lowering RGB resolution loses 56% of the bell's fine contrast and 19% of the thread contrast. The same change to the learned scalar has little effect. This measures a trained network's dependence on its inputs. A separately trained compressed memory could behave differently.

| Recall state, 512 × 512 | Bell fine | Bell medium | Thread fine | Near minus far | Bright bell area |
|---|---:|---:|---:|---:|---:|
| Intact | .138 | .327 | .623 | +.014 | 61.8% |
| Half-size RGB | .061 | .236 | .506 | +.038 | 63.1% |
| Half-size learned feature | .135 | .327 | .623 | +.014 | 62.0% |
| Clear every frame | .156 | .377 | .588 | −.004 | 34.8% |
| DLSS RR | .388 | .634 | .625 | −.001 | 29.6% |
| ReLAX | .286 | .565 | .755 | −.024 | 24.9% |
| Reference | 1 | 1 | 1 | 0 | 24.0% |

Two effects contribute to the washed-out Medusae. Relative to the reference, Recall adds more light just outside strands than farther away in the 512 test. Yet even after excluding a two-pixel border **inside the bell**, 79.2% of the remaining area is near white, versus 23.2% for the reference. Hard white clipping is rare. Clearing memory reduces this excess and even raises interior medium contrast from .182 to .298. The zero-state run is a diagnostic only. It also loses temporal denoising.

The sign of the narrow halo measurement changes at 1080p. There it is −.013 for Recall and −.037 for Relief. A dark contour can coexist with a bright field around the animal. Lowering display exposure alone reveals the surface lines but the pink folds behind the translucent surface stay diffuse. Sharpening everything or changing the tone map cannot recover all that missing structure.

[Ablations and presets](../results/optics/regions.csv) · [1080p bell and threads](../results/optics/native16.csv) · [Matched strands](../compare.html#study16/recall/relief)

## Blue is real, timing is local

At frame 79 the reference has more blue than red over many of the patches on the left. Both baselines still look reddish. On the 512 camera pan, the reference six frames earlier gives the lowest color error for both baselines. Recall and Relief match the current frame best. On the camera hold the fitted offsets are much smaller. Screen motion, a changing reflection, bias and smoothing all influence this fit. A six-frame offset here does not establish a six-frame delay elsewhere.

| Model | Blue patches at 512 | Blue patches at 1080p | Pan error in stops ↓ | Best offset in frames | 1080p paving medium ↑ |
|---|---:|---:|---:|---:|---:|
| Reference | 26 | 25 | 0 | 0 | 1 |
| Recall | 20 | 22 | .308 | 0 | .067 |
| Lag | 0 | — | .466 | 2 | — |
| Prism | 23 | 22 | .322 | 1 | .061 |
| Relit | 23 | 22 | .298 | 0 | .033 |
| Relief | 21 | 22 | .327 | 0 | .182 |
| Veil | 22 | 23 | .329 | 0 | .221 |
| DLSS RR | 0 | 0 | .787 | 6 | .436 |
| ReLAX | 0 | 0 | .766 | 6 | .503 |

Relief makes individual paving joints visible far into the image while retaining the blue. The smaller grooves and their continuity still leave a gap. It also changes color faster from frame to frame than the reference during the pan (.213 versus .178 stops on average). The older Lag run lost the blue in the 512 test. The next design should encourage long accumulation of stable structure while preserving prompt changes in local illumination. A single longer time constant risks obscuring the feature we want to keep.

[Pan and hold](../results/optics/pavement.csv) · [Every frame](../results/optics/pavement_frames.csv) · [Native color](../results/optics/native_blue.csv) · [Native texture](../results/optics/native15.csv)

## What changed in training

All ten continuations use Recall's six-channel FP32 history. One bilinear warp transports HDR color, log depth, coverage and a learned feature. The [CNN](../surf.py) reads current and reprojected samples at the same per-frame exposure. Its stride-one branch works at the output pixel. Context at 1/3, 1/6 and 1/12 scale helps choose the new color, the current ray contribution and per-channel reuse. All inputs are standard renderer passes. Synthetic geometry, clean signals, paired draws and diagnostic masks are confined to training or evaluation.

* **Prism** continues Recall with moving curved strips, subpixel visibility and rare paths. Some motion is visible only in radiance. **Facet** uses the same schedule with a nonlinear fusion layer at native resolution. Opposite copies of the old eight outputs and a signed projection after LeakyReLU preserve the initial prediction. Facet gains .0001 in overall edge transfer over Prism for about .68 ms more.
* **Relit** continues Prism with additional sparse, normal-dependent lighting on real training geometry and an edge loss. Near a clean boundary the loss penalizes shared high-frequency errors and disagreement between independent draws. **Span** adds two residual attention blocks to the same experiment. Two heads compare 6 × 6 windows of normalized features at 1/12 scale. The second grid shifts by three sites with replicated borders. The [NVIDIA disclosures and installed-model probes](research.md) motivated this test. They do not establish the topology of a shipping model. Span buys only a small reduction in quiet-patch flicker for about .27 ms.
* **Relief** continues Prism with the boundary loss and grooved reflectors. Smooth and sharp changes in normal, occlusion and independent reflected lighting give the network examples of structure that survives sparse samples. Training includes no test assets. The improvement in the paving is especially visible at 1080p. The Relief and Relit runs differ in seed, duration and training mixture, so this comparison alone cannot isolate each cause.
* **Glide** starts from Relief. The new [motion loss](../train.py) weights moving, high-contrast contours. It penalizes the change in prediction error along backward motion tracks, allowing the true edge or its illumination to change. A second term penalizes a shortage of signed contrast in a local window shared between both noisy draws.
* **Veil** adds [procedural curved films](../training/materials.py) with surface highlights, sparse paths and independently moving detail behind them. **Arc** repeats Veil with an extra input to the context encoder. It sees signed motion clipped at four pixels per frame and the per-axis interpolation strength 4f(1−f), where f is the fractional pixel displacement. A zero-initialized 5 × 5 stride-three convolution injects these four features before the first context activation. Arc initially produces the same output as Relief. The network learns how velocity and interpolation affect reuse. There is no hard motion rejection.
* **Silk** continues Veil with a robust penalty on spatially localized disagreement between two independent draws, plus an error term for shared structure in two frequency bands and an 8 × 8 patch brightness term. These losses do not change the inference graph.
* **Glaze** starts from Veil with Silk's seed and optimizer. It replaces 48% of the layered draws with beveled translucent surfaces and reduces the sparkle penalty weight from 2.3 to .68. The bevel can be brighter or darker than both faces. Light and surface motion can be independent. This is a joint intervention.

### Training record

The table links to the four validation snapshots per run. Each row gives the selected update and the total training budget. The snapshots include elapsed training time and component losses. The [training recipe](../refine.sh) fixes each seed, learning rate, parent and set of options.

| Run | Parent | Seed | Selected / trained | Main finding |
|---|---|---:|---:|---|
| [Prism](../results/prism/training.jsonl) | Recall | 8135 | 1800 / 2400 | Old-edge residue fell after training with moving strips and rare paths. |
| [Facet](../results/facet/training.jsonl) | Recall | 8135 | 1800 / 2400 | Extra native nonlinear fusion gave little gain for its cost. |
| [Relit](../results/relit/training.jsonl) | Prism | 5471 | 3200 / 3200 | Quiet patches steadied while fine paving contrast dropped. |
| [Span](../results/span/training.jsonl) | Prism | 5471 | 3200 / 3200 | Adding attention changed pulse only slightly. |
| [Relief](../results/relief/training.jsonl) | Prism | 8585 | 1800 / 2400 | Grooved materials helped recover paving joints. |
| [Glide](../results/glide/training.jsonl) | Relief | 9391 | 2400 / 2400 | Lower rim jitter came with weaker reflected detail. |
| [Veil](../results/veil/training.jsonl) | Relief | 9391 | 2400 / 2400 | Moving films restored more rim and paving contrast. |
| [Arc](../results/arc/training.jsonl) | Relief | 9391 | 2400 / 2400 | Extra velocity cues lowered mirror residue at a speed cost. |
| [Silk](../results/silk/training.jsonl) | Veil | 14933 | 1800 / 2400 | Cleaner random motion came with softer edges and longer trails. |
| [Glaze](../results/glaze/training.jsonl) | Veil | 14933 | 2400 / 2400 | The glass pan improved at 512. Native edges stayed soft. |

### Input audit

On Medusae frames 72–79 at 512, the mean noisy RGB under the bell material was (.239, .284, .519), close to the reference (.238, .287, .524). Yet the median individual channel was .0002 versus .2322. For the rings, median values were .0168 and .1139. A near-black sample is weak evidence of a dark object. These scenes challenge both log compression before averaging and absolute-error training. The exposure-normalized log inputs are supplemented by linear averages before taking logs at the coarser scale. Read the [training corpus audit](training.md) for the caustic outliers and the missing combinations of motion and lighting.

## How the probes work

* [Regional transfer](../studies/regions.py) starts at frame 56 and scores frames 72–79 using one reference exposure. It averages log(1 + exposure × RGB) across channels. Fine structure is the signal minus a 5 × 5 mean. Medium structure is the 3 × 3 mean minus the 11 × 11 mean. Transfer is the projection onto the corresponding reference band divided by reference power. A value of one recovers its signed contrast. Uncorrelated noise can remain, so also inspect stills and paired measurements.
* Material roughness isolates bell (.14), threads and lace (.43) and seven paving materials in the bottom 40%. The interior excludes two pixels at the bell boundary. The near band is water within two pixels of threads and away from other parts. The far band is water six to eight pixels away. Near minus far subtracts each band's reference bias before differencing. Bright area counts mean display RGB above .95. White clipping requires all display channels above .999. These are region averages, sensitive to scale and nearby geometry.
* [Native renders](../studies/native_detail.py) start from empty history at 68 and use the same 12 frames for every method. Score frame 79 once at 1920 × 1080. The independent Alley and Medusae references comprise two 128-spp estimates. Their cross product estimates clean band power, reducing noise bias in the denominator. The log transform and finite samples still introduce uncertainty. The viewer shows their linear average. Gallery uses 128 spp. No 1080p temporal score is inferred from these stills.
* [Blue reflection](../studies/pavement.py) averages linear RGB in 48 tiles in the lower left of the paving crop. Tiles measure 16 × 16 or 32 × 32 pixels. Compute log₂((B + .0001)/(R + .0001)) per tile. The counts above use strictly positive values from the blue_area column. The separate blue_tiles column counts reference tiles above .20 stops for a stronger-color diagnostic. Search offsets 0–16 for minimum mean absolute error against older references at the same screen location. Hold frames are 16–39 and pan frames 56–113.
* [Moving ring test](../studies/rings.py) uses two separate 1-spp draws and matched reference motion. It looks within two pixels of the ring boundary at sites that have reference detail and a visible change over two frames. On a moving ring pixel whose previous sample still belongs mostly to the ring, take the current high-frequency error minus the warped previous high-frequency error. Jitter is its mean absolute value across both draws. Random RMS comes from half the mean squared difference between the two changes. Shared RMS uses their mean product, floored at zero before the square root. Shared error includes reference noise and reprojection errors. These terms measure changes in log contrast, not literal pixel displacement. The contrast transfer and independent-draw difference use the wider silhouette mask.

## Reproduction and limits

Run the environment setup through LD_LIBRARY_PATH in the [server instructions](training.md#experiments-and-reproduction). Skip the old paired-clip generation command. The new recipe builds only validation crops on disk (1.18 GiB). The training windows and evaluation clips together take 43 GiB in shared memory. Two optional native timing clips use another 2.32 GiB on disk. Check space with `df -h . /dev/shm` first. The [recipe](../refine.sh) can run the full set from Recall, or selected names from their saved parents. It writes training outputs in the new directory. It does not replace existing checkpoints.

```bash
export RUN=$(mktemp -d results/cache/rill-replay.XXXXXX)
export BANK=$(mktemp -d /dev/shm/rill-train.XXXXXX)
export EV=$(mktemp -d /dev/shm/rill.XXXXXX)
python - <<'PY'
import json
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT, extract
(ROOT / "validation").mkdir(exist_ok=True, parents=True)
for i, key in enumerate(json.loads(SPLIT.read_text())["validation"]):
    extract(("validation", i, key))
PY
python -m rill.datasets.long_windows "$BANK"
bash rill/refine.sh
python -m rill.controls "$EV"
```

The train split contains 264 sequences. Each has two disjoint 128 × 128 windows spanning 32 frames. The active window rotates midway through training. Each update uses four paired 96 × 96 crops, 20 consecutive frames and separate 1-spp draws. On 70% of updates, one pair is procedural. With flutes enabled, 68% of those draws use grooves. Veil also replaces a different pair with a layered surface on 77% of updates. Validation uses the original 22 held-out IDs. The lowest validation objective among four checks selects the checkpoint. Compare the same metrics across models since the objectives change. We used the stress scenes repeatedly to guide development. Their scores are descriptive, with no claim of unbiased performance on new scenes.

The recorded study uses the saved weights on the compute server. The following commands regenerate the main measurements in a scratch directory. The optional preset probe requires the benchmark adapter from the [installed model study](research.md#measurements-on-the-server). Omit the hints flag if only the default implementation is available.

```bash
dst="$RUN/study"
mkdir -p "$dst"
models=(rill/work/{recall,prism,facet,relit,span,relief,glide,veil,arc}.pt)
python -m rill.studies.regions "$dst/regions.csv" "${models[@]}" --hints
python -m rill.studies.rings "$dst/rings_final.csv" "${models[@]}"
python -m rill.studies.rings "$dst/rings_pan.csv" "${models[@]}" --pan
python -m rill.studies.pavement "$EV" "$dst" rill/work/lag.pt "${models[@]}"
for scene in 13_kinetic_mirror_gallery 15_lantern_alley 16_midnight_medusae; do
    python -m rill.studies.native_detail "$scene" "$dst" "${models[@]}"
done
glass="$RUN/glass"
weights=(rill/work/{veil,silk,glaze}.pt)
python -m rill.studies.glass "$EV" "$glass" "${weights[@]}"
python -m rill.studies.glass "$EV" "$glass" "${weights[@]}" --native
python -m rill.studies.pavement "$EV" "$glass" "${weights[@]}"
python -m rill.studies.regions "$glass/regions.csv" "${weights[@]}"
python -m rill.studies.rings "$glass/rings_pan.csv" "${weights[@]}" --pan
python -m rill.reports.trail_sheet "$EV" "$glass/rings.png" "${weights[@]}" --rings
python -m rill.reports.trail_sheet "$EV" "$glass/alley.png" "${weights[@]}" --alley
```

For the Silk comparison use a separate destination and the three weights relief, veil and silk in that order. Each set has its own native render and control rows. Keep results from different renders separate. Only the small derived tables, comparison sheets and plot series need to accompany the viewer.

### Viewer integrity and portability

An early local page listed more models than its image sheets contained. A crop labeled Veil could show RR. Discard comparisons from that version. Reload [the viewer](../compare.html) and look for **VEIL STUDY**. The page now checks sheet dimensions, hides failed loads and keeps separate model orders for each render. A stale page in an open tab still needs a refresh. Stage the complete set of assets before replacing the page. Run `python -m rill.reports.check_viewer path/to/staged/compare.html` from the project root and repeat without a path after publication.

* The [viewer check](../reports/check_viewer.py) runs the page logic with Node and matches every selected crop to the actual model name and frame number in the PNG using Pillow's default font. Use the same Pillow font as the render process. It also checks swapping, zoom, missing-image handling and direct links. This test does not render a browser window.
* The [benchmark](../benchmark.py) uses 40 measured passes over 12 frames per clip after three warm-ups. It includes exposure, motion warp, network evaluation, color and state writes. The measurements exclude rendering and host transfers. The model uses ordinary PyTorch. The faster deployment numbers use optional, fixed-shape TensorRT engines. The image comparisons use FP16 PyTorch. No INT8 speed or quality is inferred.
* Each new checkpoint passed CPU, CUDA, and 1920 × 1080 FP32 ONNX Runtime checks. Prism, Facet, Relit and Span also passed the Apple MPS smoke test. ROCm, Blender and an end-to-end Metal render remain unverified. Keep working weights, ONNX exports, engines, videos and raw logs on the compute server.
