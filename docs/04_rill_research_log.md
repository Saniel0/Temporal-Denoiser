# Rill research log · 12 December 2026

[Current models by frame budget](../rill/shortlist.md) · [Compare the moving rings](../rill/compare.html#rims/glint/lattice) · [Lightwell at 1080p](../rill/compare.html#study14/ripple/calm) · [Pavement in motion](../rill/compare.html#glassalley/calm/crest) · [Inspect history and lighting response](../rill/lighting.html)

## What matters for a usable result

The working target is a clean 1-spp animation with full-resolution detail, stable moving surfaces and few trails. A delay in slowly varying light is acceptable. A delay in a moving silhouette is costly. The central engineering question is how to trust distant samples for illumination while finding the same surface accurately enough to reuse them. The generator provides averaged HDR, diffuse albedo, normal, depth, roughness and backward motion. All inference candidates are standard PyTorch graphs. Vendor runtimes are comparison or optional timing tools.

Use **Glint** for the current fast baseline and **Lattice** to prioritize stronger edges. See the [measured comparison](../rill/results/by_budget.csv) for 75 models and two controls. The early baselines are **Veil** for general appearance, **Crest** for medium contrast, **Ripple** for cubic reprojection and **Still** for extreme stability. Still loses too many moving edges to recommend for general use. Avoid **Tide** on long sequences. The older fast option **Reveal** runs at 2.75 ms, with softer detail. Veil takes 3.33–3.41 ms at 1080p on the RTX 3090 using resident FP16 TensorRT. These are medians on two clips. Eager PyTorch takes 7.09–7.27 ms. [Measurement protocol and previous models](../rill/docs/optics.md)

## 1. What the installed RR implementation revealed

[Library and launch inspection](../rill/docs/rr_study.md) and [papers and integration notes](../rill/docs/research.md) separate public descriptions, observed GPU work and hypotheses. The observed default matched preset F on the probes. Traces are consistent with repeated multiscale stages and history access. They do not reveal weights, a complete graph, an exact hidden-state layout or a definitive history length. No old CNN graph was extracted. Claims about the older architecture are weaker than the measurements on the installed presets.

The controlled [one-stop light test](../rill/docs/lighting.md) freezes the camera and geometry. RR F passes .014 of the initial color step and .399 after 24 frames. Its 6 Hz response is .014 for color and .012 for brightness. D and E also suppress rapid color changes, but their brightness response is about .52. A line crossing a surface can be handled promptly. There is no single delay that reproduces all of these effects.

I varied the random history independently from the following 48 samples at fixed illumination. With two independent starts, earlier noise explains 85.0% of RR F's remaining pixel variation after 48 shared frames. With an identical 24-frame startup and only 24 differing frames before the join, the corresponding value is 28.4%. Still reaches 8.44% and .89%. These are shares of variation for two prefixes and two continuations on one crop. A locked-in early error can also produce a large share. [Method, absolute magnitudes and translated probe](../rill/docs/lighting.md#does-the-older-history-actually-matter)

## 2. Which training changes worked?

* Full-resolution RGB memory and a stride-one path preserve the high-resolution appearance more effectively than earlier low-resolution recurrence. The context encoder still downsamples. Increasing overlap in Weft does little by itself. [Early architectures](../rill/docs/overnight.md) · [Medium contrast](../rill/docs/contrast.md)
* Calm's delayed synthetic light targets and motion-aligned color loss reduce fixed pavement variation by 19% relative to Crest. The hue disagrees less across independent draws. During the actual pan, it loses the blue patch at frame 79. Its moving ring profile barely improves. [Calm and Tide](../rill/docs/lighting.md#what-calm-fixed-and-what-it-missed)
* Tide separates two RGB memories, but both retain little old information on the steady test. On Lightwell the signed log brightness error over glass rises to +2.53 by frame 119. FP32 and forcing the two memories equal both reproduce it. This is a long-rollout failure that 16-frame validation and a 12-frame native preview missed. [State interventions](../rill/results/temporal/drift.csv)
* Brook is the continued 32-frame control. Still adds direct penalties on RGB changes along reliable tracks at 1, 4 and 16 frames and reduces pressure for instant pixel and patch agreement. Steady variation reaches .00378 versus .00312 for RR. The real pan's fitted delay hits the maximum tested 16 frames. Lost moving ring steps rise from 13% in Brook to 18% in Still. [Stability results](../rill/docs/lighting.md#what-the-32-frame-training-changed)
* Ripple recovers fine contrast on the 1080p glass outline (.680 versus .561 for Crest) and inside Medusae (.227 versus .150). Its benefits vary by scene. Fine transfer on the fixed pavement declines. [Scene measurements](../rill/docs/edges.md#what-happens-away-from-the-rings)

## 3. Why edges still look soft

A three-pixel contrast measure puts Calm (.685) close to ReLAX (.698). The one-pixel step tells a different story. Calm reaches only .476 compared with .899 for ReLAX. RR has the lowest displacement and loses just 3.4% of eligible steps. Measuring only the central step would also miss RR's better three-pixel recovery and temporal behavior. [10,066 profile measurements per draw](../rill/docs/edges.md) · [Moving mask and random shimmer](../rill/results/temporal/rings_pan.csv)

The measured gap survived a new signed step loss in Ledge, context modulation in Inlay and cubic sampling in Bezel. With Crest the central response is .466. Nearest sampling yields .482. Retaining taps from the same material side reaches .597 but increases wander. A perfect previous image gives .667 and supplying the aligned answer as RGB gives .873. These privileged tests isolate the importance of both history content and sampling. They are evaluation only. [Ablations, limitations and learned alternatives](../rill/docs/edges.md#where-does-the-central-step-go)

## 4. Data integrity and coverage

Training uses 264 IDs and a separate 22-ID validation set. The rendered glass supplement has 16 train and 4 validation clips. Test geometry, noisy samples, references, vendor outputs and diagnostic masks never enter optimization. Validation selects checkpoints. Repeated examination of four stress scenes guides research, so these scenes are development diagnostics even though the images and assets remain outside training. A final unbiased assessment would require fresh unseen scenes.

* [Training motion audit](../rill/docs/motion.md) documents a double traversal bug in Mitsuba. The renderer and builder could update different views of a scene. Existing samples and references stay intact. The original sparse correction covered camera holds. [Full archive repair](../rill/docs/repair.md) uses camera-ray consistency to find displaced positions as well as erroneous motion. The original lighting and shading remain a limitation.
* [Test animation audit](../rill/docs/archives.md) isolates seven affected clips. The historical comparison table must stay separate from corrected comparisons. Scenes 13–16 are unaffected. Original files stay intact. Each rebuilt scene is checked and both vendor controls are recomputed.
* [Boundary coverage](../rill/docs/edges.md#which-material-edges-are-missing-in-training) shows a moving-edge density comparable to Mirror Gallery, but about one sixth of Medusae. In the older procedural examples guide color often disagrees with visible radiance. The new shared-light pigment examples are generated on demand, with no asset reuse or added render storage. Unconditional diffuse sharpening would be harmful on several scenes.

The follow-up checked 1.310 billion primary hits. Of 173 animated cube tracks, 155 had positions that match the animated surface but miss the pixel that produced them. The 18 genuine tracks came exclusively from animated hair clips. Correcting a displacement during a camera pan needs camera reprojection. Blindly setting flow to zero would create a second error. The [object table](../rill/results/surface_poses.csv) includes training and validation IDs with their original split. [Small fresh renders](../rill/datasets/rigid_clips.py) supply actual rigid motion in other families.

The [layered glass check](../rill/docs/archives.md#why-the-glass-membership-count-went-the-wrong-way) also explains why a high count of wrong previous object IDs need not imply incorrect motion. In the recaptured scene 09, 96.5% of the mismatches occurred at a closer intervening surface. Direct projected motion was accurate to .000030 pixels.

## 5. Reproduction and safeguards

[Project commands](../rill/README.md) · [Training recipes](../rill/refine.sh) · [Lighting experiments](../rill/docs/lighting.md#reproduce-the-response-measurements) · [Historical results](../rill/results/comparison.csv)

The working checkpoints, model exports, GPU plans, logs and raw captures stay on the compute host. The local reports are small numerical tables and image sheets. Check the viewer after each new group with `python -m rill.reports.check_viewer` and `node rill/check_light.js`. This validates both sides of each crop against the rasterized model and frame labels. A stale sheet once showed a vendor image under an experimental model's label.

For a new checkpoint, test the full sequence from a cold start, motion holds, independent input streams, sudden lighting changes and at least one moving contour. Inspect detail, drift and trails together. CPU, CUDA and ONNX checks on one platform do not establish MPS, ROCm, INT8 or Blender performance. The original FP32 ONNX check for Still exceeded the pointwise tolerance on 25 of 6,220,800 RGB values. An independent replay and a fresh export at the same tolerance passed. That intermittent discrepancy should be rechecked before a release.

The [direct training migration](../rill/docs/repair.md#installed-training-data) and its full reread completed. It changed 216 training NPZs and 18 validation NPZs and preserved sampled radiance and references. All source guide corrections are now available through the usual data loader. The 1.6 GiB sparse backup is on the server. An ordinary load and the overlay-aware load agreed on clips 015 and 226.

## 6. Separating reconstruction from tracking

[Positive local filters](../rill/docs/edges.md#what-changes-when-the-network-learns-its-own-local-filter) did little for central contrast or edge position. [Tint](../rill/compare.html#glassrings/tint/nrd-relax) raised single-pixel contrast transfer from .452 to .554 relative to Cove. Most of the gain comes from predicting a signed material adjustment, shown by Etch's .547 on the original data. Wander remains near .35 pixels. Tint still has a nine-frame pavement delay and excessive bloom. These outcomes motivated a separate test of a learned factor inside the RGB history.

The [new motion supplement](../rill/results/rigid.csv) adds 16 training and four validation sequences at a cost of 705 MiB. All 20 passed forward projection and independent relative-transform checks. These are recaptures of training-family and validation-family seeds with the updated callback. Their split membership is inherited from the source IDs. The old and corrected training cohorts are tracked separately.

## 7. After correcting training geometry

The [independent hold check](../rill/docs/repair.md#original-hold-detector-after-repair) found zero contradictory moving objects after the repair. Before correction, 1,233 object-frame pairs met the same failure criterion. With [the corrected crop bank](../rill/results/transport/coverage.csv) the moving-edge density dropped by 8.6% in training. Each new motion clip supplies real moving steps. That coverage change alone barely affected moving ring clarity. [Cliff, Mesa and Flint results](../rill/docs/edges.md#what-changed-with-motion-examples-and-material-scaling)

All six follow-ups in this group use the installed guides and start from Crest. The [controlled target experiment](../rill/docs/lighting.md#what-the-target-delay-buys) shows why the slow lighting target is too blunt. At frame 79 in Lantern Alley, Mesa loses all 26 blue reference tiles. Amber predicts a blue area of 20 tiles but increases steady frame variation by 39%. Reducing the delay also cuts the signed brightness error in the Medusae bell by about 75%. Thin strands get darker and lose detail. An improvement in mean color does not guarantee clear strands.

[Ochre](../rill/compare.html#pan/ochre/veil) and [Topaz](../rill/compare.html#glassrings/topaz/nrd-relax) offer the strongest combination of immediate pavement color and glass detail in this group. The display adjustment recovers more of the central step than changing the representation of RGB stored in history. None of the three prompt models retains substantial dependence on an earlier noise stream after 48 shared frames. Ring position still wanders more than in either vendor control. Keep [Veil](../rill/compare.html#crop16/veil/ochre) as a check on fine strands.

## 8. Test installation and verification

The ordinary `data/test` path now contains the [corrected test suite](../rill/docs/archives.md#installed-test-set). The new seven include scenes 03, 04 and 08–12. All 16 clips passed the [installed projection check](../rill/results/repaired/projections.csv) with no off-ray hits. The [capture comparison](../rill/results/repaired/changes.csv) confirms lighting changes in hair and face with unchanged geometry guides. The old evaluation cache rejected exactly the seven replaced clips. Published historical videos, score files and previously trained weights keep their original provenance.

The render host retains `data/test_legacy_v1` for direct access to original test data and `data/train_geometry_legacy_v1` for sparse reversal of training changes. Avoid editing a hard-linked test file in place. Replace the path atomically if subsequent corrections become necessary.

## 9. Repeatable comparison on repaired data

[First 62 methods](../rill/results/repaired/expanded_means.csv) · [992 scene rows](../rill/results/repaired/expanded.csv) · [Join and integrity checks](../rill/reports/repaired_scores.py)

The 60 earlier Rill checkpoints and two controls now have scores for all 16 current clips at 1 spp. Seven rebuilt clips were evaluated again. The other nine match the original data. Use `python -m rill.reports.repaired_scores --extended` to build this table. Trail has enough samples on nine clips. Missing engine values on Ripple and Bezel mark failed numerical agreement for those optional engines. The PyTorch models were still evaluated. Later trials use freshly measured complete suites and their own `corrected.csv`. The `--latest` merge checks agreement of every field of both repeated vendor controls on every scene before accepting additional results.

## 10. Does RR work at a single scale?

The [independent input and output sweeps](../rill/docs/rr_study.md#separating-render-size-from-output-size) tested six pairs of resolutions at four hints. With the render size held at 960×540, the contracting and expanding work grids stay unchanged as the target grows to 1920×1080. The installed default and F schedule extra history and output work as the target grows. The contraction is also present at native 1080p. This favors a multiscale interpretation. It cannot establish the exact feature tensor size, type of downsampler or whether individual stages process native detail internally. [All 96 frame traces](../rill/results/rr_grid/grids.csv) passed the ordered grid check.

## 11. What full resolution changes

[Methods and track comparisons](../rill/docs/capacity.md) · [Fresco and Ochre in motion](../rill/compare.html#glassrings/fresco/ochre) · [Lightwell pan](../rill/compare.html#pan/fresco/ochre) · Frame 79 (local `rill/results/fresco_look/crop13.png`)

The **10 ms ceiling** applies to a final 1080p deployment on the 3090. The slower networks test ideas that can be transferred into that budget. Fresco keeps all 13 convolutions at the input dimensions. It needs 25.76–25.88 ms with FP16 TensorRT and 57.46–58.86 ms in eager PyTorch. Its moving gold rim is visibly cleaner. Random rim variation drops by 13% from Ochre. Width and position stability also improve on the same visible samples. This is worth pursuing even though the full model is too expensive. Fresco misses 19% of strong moving steps and still has mottle on glass, missing reflections and broken glowing strands.

[Shared support](../rill/results/fresco_look/shared.csv) corrected a tempting explanation for lower wander. Edge visibility changes between models, but the improvement survives matching on exactly the same 10,809 visible pairs. The shared sample is biased toward easier profiles, so report loss of steps on the entire set too. The clearest remaining gap from RR in that matched sample is position error, .514 versus .269 pixels.

The follow-up trials separate native outer layers, training-only supervision by Fresco and the choice of which history samples to mix. The motion study holds reprojection fixed and compares input representations. [Arc](../rill/docs/optics.md#training-record) previously tested clipped velocity and symmetric phase in the coarse context branch. It reduced mirror trails but left noisy moving contours. The new comparison includes the deviation of each vector from its local mean near a discontinuity.

## 12. Acuity, stability and motion encoding

[Architecture and timing](../rill/docs/capacity.md#results-of-the-smaller-alternatives-to-fresco) · [Motion encodings](../rill/docs/motion_inputs.md#results-of-the-three-encodings) · [1080p moving rings](../rill/compare.html#rims/lattice/glint)

Adding the same 173,132 weights at full resolution or on the context grid cost very different amounts. Neither Forge nor Vault made the moving edge much stronger. Exposing four history samples to Sieve made a larger difference. Its higher step contrast came with much more random shimmer than Fresco. Atrium kept two context layers at native size, ran the deeper layers at half and quarter dimensions and returned to full size for synthesis. It reached 11.96–12.03 ms median and 12.24 ms worst p95. This still exceeds 10 ms. The two most useful lessons below that ceiling were training a small network against Fresco's common detail across two noise draws (Glint) and transporting extra local statistics in a single warp (Lattice). The former reduces random variation. The latter preserves more edge contrast.

The original Arc motion inputs clipped about 24% of moving boundary pixels in the audited windows. Pace used bounded speed, Orbit added signed and unsigned subpixel phase, and Shear added velocity relative to its neighbors. All three kept the actual warp coordinates unchanged. Shear reduced the mirror residue about 5% versus Ochre while losing a little edge contrast and costing about .8 ms extra at 1080p. A [reversed-time training proposal](../rill/docs/motion_inputs.md#direction-of-time) remains untested. All queued runs used chronological sequences.

## 13. Fine strands, neon and training coverage

[Filament and lace ablations](../rill/docs/strands.md) · [Wall and sign diagnostic](../rill/docs/walls.md) · [Training archive revision](../rill/docs/archives.md#luminous-curves)

Surf is the early CNN with five native history channels. Its low sensitivity to individual sample paths makes thin lines appear quieter, even where it underestimates their radiance. Separating filaments from glowing lace revealed opposite failure modes across generations. Recall overlights filaments and their immediate surroundings. Atrium often suppresses them. Bypassing Atrium's display-only albedo gain helps without touching the stored RGB. Clearing the history raises noise. The native frame shows fine transfer of .275 on the combined strand and lace mask in Atrium and .687 in RR.

The ordinary server directory now has 292 clips, including six newly rendered training sequences. The expanded split is 270 training and 22 validation. The validation and test sets received no new examples. Both Gauze and Wick refine Linen. Only Wick uses the new luminous curves. It recovered a much clearer blue sign and more of the translucent bell, while increasing variation on the walls and reducing glass outline detail. The [lighting probes](../rill/docs/lighting.md#slower-relighting-in-the-reduced-native-models) verify much stronger suppression of rapidly alternating light. After 12 common frames the old noise stream accounts for only 1–1.4% of output variation in these two models, compared with about 95% for RR. Allowing a long lag does not by itself yield the persistence or stability of RR.

## 14. End of the current queue

All scheduled runs finished. The [shortlist](../rill/shortlist.md) uses the slower p95 of the two measured 1080p clips. [Linen, Gauze and Wick](../rill/docs/capacity.md#can-a-narrower-atrium-meet-the-budget) fit under 10 ms with the engine, but their eager PyTorch medians exceed 18 ms. The [corrected table](../rill/results/repaired/latest.csv) contains 1,232 rows, 16 scenes × 77 methods. All 15 newest checkpoints were selected by validation only. The project uses held-out test images to diagnose weaknesses and compare designs. Repeated inspection affects architecture decisions, so a separate blind suite would be appropriate before publishing a final ranking.

The local viewer uses a single set of native captures for all four hard scenes, a common row order, and matched vendor and reference pixels in the 512 comparison groups. Its automated test checked 11,541 selections across 332 sheets. The lighting viewer checked 18,240 samples. The ported models passed the CPU and CUDA checks on the training server and the fixed-size FP32 ONNX checks. The new checkpoints have no verified INT8, MPS, ROCm or Blender performance numbers. The final deployment budget remains 10 ms. [Measured quality and latency](../rill/results/by_budget.csv) · [Source of the table](../rill/reports/by_budget.py)

## 15. Final comparison and reproducibility

[Release guide and commands](../rill/release.md) · [75 experiments and validation histories](../rill/experiments.md) · [Negative results and interpretation](../rill/lessons.md)

The screening room has the 16 complete 1-spp test scenes with six Rill models, NRD ReLAX, DLSS RR and the 1,024-spp reference. Each of four new 1080p detail comparisons processes all 120 native frames before cropping. The [manifest](../rill/results/screening.js) identifies all 20 movies, totaling 2,400 frames. All eight cached fields, including the first ray, guides and reference, matched the installed archive at storage precision for every test scene. The 20 frame-79 posters on the review machine were verified by SHA-256.

The seven test recaptures also invalidated existing video comparisons. The [DaND rebuild](../rill/refresh_videos.py) refreshed 1 and 4 spp in both established layouts. All 32 standard movies are under `results/videos/dand/`. The 32 Compact 792 comparisons keep their dedicated folder. The [index](../rill/results/dand.js) distinguishes replacements from retained movies. Archive files and pre-repair benchmark tables are separate from movie publication.

## 16. Code consolidation and replay checks

The early reduced-grid network and native-history variants share convolutions, identity initialization for new branches, depth preprocessing, padding, pass order and history reads in [layers.py](../rill/layers.py). [Surf](../rill/surf.py) installs the optional branches in a defined order when loading and converting models. Matched training conversions isolate each branch's CPU RNG. The four late-stage recipe scripts share [one schedule](../rill/schedule.sh). All 13 tested argument combinations produced the same ordered training arguments after consolidation. The two families keep separate state layouts. The comparison and evaluation code share the causal frame loop, while native crops stream to host memory to limit VRAM use.

[The parity check](../rill/parity.py) used fixed inputs with zero, fractional and larger motion on an odd-sized grid. Before and after consolidation, SHA-256 matched for all RGB outputs and complete states across three successive frames for each of the 75 CPU checkpoints and the six CUDA FP16 finalists. The command accepts a fresh file with `--record`, then the same file without that option for comparison. Add `--release --device cuda` for the six published networks. This is a regression check on one system. Backends can differ numerically.

## 17. DaND playback and the GitHub comparisons

[Measurement details](../rill/docs/playback.md) · [Scores for all 32 standard videos](../rill/results/playback_metrics.csv) · [Gallery assembly](../rill/reports/showcase.py)

A low quiet-region error and a slow response to light can occur together. On the first Lightwell transition at 1 spp, the fitted delays are three frames for DaND and five for DLSS RR. DaND tracks the eight-frame color change with 25.0% lower mean absolute error. At 4 spp the difference is 19.6% and the fitted delays match. In quiet regions RR has lower average residual variation at both sample counts. DaND is quieter than OptiX on Lightwell. Over the full suite OptiX is slightly ahead at 1 spp and DaND is slightly ahead at 4 spp. The comparison uses decoded display values and is sensitive to compression, spatial filtering and the quiet-region mask. The two reproducibility runs produced identical tables.

Four synchronized [gallery clips](media/) combine DaND with Glint, Lattice, Wick, Fresco and both vendor controls. The 1,024-spp reference in each grid comes from the same source archive as both input videos. The 16-scene Rill collection retains Gauze and Atrium. The two animated previews use actual decoded video. [Architecture diagrams and timing notes](../README.md) explain what each model stores, where context is reduced and how the comparison timings were obtained.
