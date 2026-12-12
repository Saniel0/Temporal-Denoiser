# Moving edges with separate history samples and larger decoders

[Research log](../../docs/04_rill_research_log.md) · [Earlier edge profiles](edges.md) · [Lighting experiments](lighting.md) · [Source](../surf.py) · [Correspondence](../correspondence.py) · [Training commands](../refine.sh)

## Why try a larger network?

The fast models mix four previous samples before the network sees the current surface. Two sides of a boundary can have different colors and unrelated histories. No later convolution can uniquely recover both colors from a single interpolated RGB value. In a diagnostic using the true ring membership to filter history, the central contrast rose from .466 to .597 for Crest. Wander got worse. The experiment suggests two separate questions. Can the model associate individual samples with the visible surface? Can it reconstruct a clean contour when some of those samples are missing?

Ochre addresses material contrast with three smooth learned gains. Its native path still goes from a single 3 × 3 convolution straight to eight logits after adding the context output. This saves work but severely limits nonlinear processing at the original pixel spacing. The following comparisons test both the placement of additional layers and the representation of past samples. The [previous native NGX benchmark](../../temporal_denoiser/runs/fast02/native_comparison.md#gpu-inference-times) measured RR at 9.32 and 9.74 ms in these scenes at 1 spp. It used different windows, omitted four warm-up frames per pass and predates these runs. The current final model ceiling is **10 ms per 1080p frame on the RTX 3090**. Check both the median and the 95th percentile on each clip. Engine timings below use the 3090 and device-resident 1080p inputs. The slower trials explore quality beyond the original 2–3 ms budget.

| Model | Change relative to Ochre | Parameters | State channels |
|---|---|---:|---:|
| Ochre | Control with full-resolution RGB | 176,899 | 6 |
| Forge | Deeper native decoder | 350,031 | 6 |
| Vault | Equally large context decoder | 350,031 | 6 |
| Sieve | Compare four previous samples individually | 176,915 | 8 |
| Lattice | Fit the local relationship between RGB and a learned key during reprojection | 176,907 | 11 |
| Mosaic | Fit that relationship in the current image for display | 177,774 | 6 |
| Kiln | Forge plus Sieve | 350,047 | 8 |
| Fresco | All layers at native resolution | 176,899 | 6 |
| Atrium | Native outer layers, two smaller grids for context | 176,899 | 6 |
| Glint | Training supervision from a frozen Fresco | 176,899 | 6 |

## Where to spend additional capacity

Forge and Vault each add 173,132 parameters. They have a 64-channel input projection, two residual blocks of two 3 × 3 convolutions each and a final projection. Eight outputs change the candidate color, recurrent gates and latent feature. Four other channels make a signed RGB and shared intensity adjustment for display only. The output projection starts at zero. At conversion, both variants exactly match their parent. A CPU regression checks both the output and the gradients reaching the new layer.

**Forge** reads the 16 native input channels, eight native features and eight decoded features together. All six convolutions run at the original pixel spacing. The additional branch alone uses about 358 billion multiply-accumulates at 1080p. **Vault** reads the 32-channel context feature at one third the width and height. Its last layer writes the nine pixel phases separately. This uses about 40 billion extra multiply-accumulates. Equal parameter count does not imply equal arithmetic, receptive field, access to native evidence or latency. This comparison tests a practical allocation of the same extra weights.

## Preserving both sides of the boundary

**Sieve** embeds albedo, normal, log depth and roughness in two learned channels. It stores them alongside linear RGB, log depth, coverage and the existing recurrent feature. A single nearest-neighbor grid sample with four locations per pixel reads the previous state at distinct source coordinates. Each source gets its bilinear spatial weight times a Gaussian of the distance between its learned key and the current query. The network learns the metric through the shared projection. Normalization has a lower bound of .06. If every candidate disagrees, coverage and the contribution of the past both fall. A zero history gives zero support. The architecture uses no material IDs, reference, ring label or vendor output.

**Lattice** computes a conditional color from local statistics using one bilinear read. Each pixel additionally stores one learned scalar, its square and three products of the scalar with RGB. Their interpolated values give the local variance and covariance. The covariance times the difference between the current key and the mean source key gives a color adjustment after division by regularized variance. A squared-distance term reduces extrapolation when the new surface has no nearby match. The model learns the coordinate system. This approximation assumes color varies approximately linearly with that coordinate over the footprint. A test with two adjacent constant colors verifies that both Lattice and Sieve recover over 94% of the bright side where ordinary interpolation gives 50%. That is a constructed unit test, not a result on real rings.

**Mosaic** uses similar statistics on a 3 × 3 neighborhood of current reconstructed pixels and learns the strength per color from context. It acts after the RGB history has been written. This isolates the possibility of restoring a contour without feeding enhanced contrast back into history. **Kiln** tests whether a larger nonlinear native reconstruction stage can use the separate samples from Sieve. All candidates use standard PyTorch operations. Geometric sampling and normalization are explicit. The surface descriptors, recurrent synthesis and display adjustments are learned.

## Matched training and tests

The trials share Ochre's starting checkpoint (Crest), corrected training windows, independent glass and rigid training supplements, immediate lighting targets, 24-frame unroll, seed 16337 and 1,600 updates. The loss includes paired edge profiles, temporal track penalties, medium-scale contrast and log color. New modules initialize inside a separate RNG scope. Checkpoints are selected by minimum validation loss over four scheduled evaluations. Scores from the separate 16 test scenes never enter that choice. Prior examination of those scenes informs the research direction.

```bash
bash rill/refine.sh forge sieve vault
bash rill/refine.sh mosaic lattice kiln
```

Read one-pixel contrast, loss of a visible step and displacement together. A sharp line that moves is still a failure. Also check random shimmer across independent paths, delayed reflected objects, fine detail inside the ring and in the Medusae threads, lighting response and the glass contour. A single mean score cannot settle these tradeoffs.

## All convolutions at full resolution

[Fresco versus Ochre on the pan](../compare.html#glassrings/fresco/ochre) · [Lightwell](../compare.html#pan/fresco/ochre) · [Paving](../compare.html#glassalley/fresco/ochre) · [Medusae](../compare.html#crop16/fresco/ochre)

The [installed RR traces](rr_study.md#separating-render-size-from-output-size) support a multiscale interpretation. We also tested the other extreme directly. In **Fresco**, each layer has a stride of one. Its 13 convolutions return the same spatial dimensions as the input even for odd image sizes. The two stride-two transitions are replaced by centered dilated convolutions. Dilations along the ten context layers before the final head are 1, 2, 2, 3, 4, 4, 6, 7, 3 and 2. A 3 × 3 convolution takes the place of the old stride-three transposed convolution, initialized from the mean of the nine translated phases. The lighting comparison and exposure meter use a sliding 7 × 7 average at stride one. The final global exposure scalar is the only spatial reduction. A forward-hook test checks the dimensions. The new head initialization, light pooling, dilation and effective receptive fields also change, so this measures a practical replacement of the pyramid.

| 1080p on RTX 3090 | Gallery FP16 engine p50 / p95 | Lightwell FP16 engine p50 / p95 | Eager p50, both clips |
|---|---:|---:|---:|
| [Ochre](../results/ochre/perf.json) | 3.95 / 4.05 | 3.96 / 3.99 | 8.20 / 8.36 |
| [Fresco](../results/fresco/deployment.json) | 25.76 / 26.71 | 25.88 / 26.86 | 57.46 / 58.86 |

Timings in ms use CUDA events, resident render passes, a recurrent state and RGB output. Each clip has 12 frames at 1 spp, three warm passes and 40 measured passes including the reset frame. The two engines passed recursive agreement with eager execution. The largest frame mean difference in log(1 + RGB) for Fresco was .000086. The 1080p FP32 ONNX test on CPU passed. In validation a seam ratio is undefined at stride one, so that column stays empty.

### Which improvements are real?

[Fresco training](../results/fresco/training.jsonl) attained a minimum validation score of 1.6436 against 1.7680 for [Ochre](../results/ochre/training.jsonl). On [16 corrected test clips](../results/fresco/means.csv) medium-scale contrast rose from .584 to .620. The gain comes with an increase in the 95th percentile of quiet-frame changes from .0175 to .0206. RGB history remains full resolution in both networks.

| Model | Central step ↑ | Lost ↓ | Width on shared steps ↓ | Wander on shared pairs ↓ | Shared position error ↓ | Random rim RMS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Ochre | .535 | 13.9% | 1.066 | .347 | .569 | .076 |
| Fresco | .551 | 19.0% | .943 | .312 | .514 | .066 |
| RR | .683 | 3.4% | .747 | .222 | .269 | .047 |
| ReLAX | .899 | 11.5% | .657 | .284 | .311 | .053 |

The [shared-edge check](../studies/common_edges.py) is necessary because [ordinary edge profiles](edges.md) only have a defined position when an edge is detected. Two independent 1-spp draws contribute 20,132 profiles. [All four methods](../results/fresco_look/shared.csv) found the same 14,469 profiles and 10,809 adjacent-frame pairs. Restricting width and motion to that common support still gives Fresco 11.5% narrower steps and 10.2% less wander than Ochre. Width and error are measured along the sampling axis in pixels. The central step, loss rate and [random variation of the rim](../results/fresco_look/rings_pan.csv) use the original masks, including failures. Fresco lost 1,850 steps that Ochre kept, while recovering 817 that Ochre missed. Lost includes reversed steps and steps weaker than 20% of the reference. These counts do not represent independent objects.

- Mirror Gallery (local `rill/results/fresco_look/crop13.png`) shows a visibly smoother gold ring, with softness in the reflection. The [four-frame residual](../results/fresco/reflections.csv) in vacated mirror pixels drops from .238 to .173.
- Lightwell (local `rill/results/fresco_look/crop14.png`) recovers more of the rim. [Fine / medium transfer](../results/fresco_look/glass.csv) in the pan rises from .334 / .675 to .410 / .786. RR reaches .490 / .952. The frosted interior remains mottled.
- Paving (local `rill/results/fresco_look/crop15.png`) keeps the blue reflection. In [frame 79](../results/fresco_look/pavement_frames.csv), 21 of 48 tiles classify as blue, compared with 20 for Ochre and 26 for the reference. Some joints are soft.
- Medusae (local `rill/results/fresco_look/crop16.png`) still has broken and glowing strands. [Bell bias](../results/fresco_look/regions.csv) falls from +.057 to +.014 and fine transfer rises from .124 to .162. Fine transfer is still well below RR's .388. Thread brightness error becomes more negative, from −.089 to −.112. A less biased bell does not imply a clean thread.

### Transferring quality to smaller models

**Atrium** preserves the first two context layers at native resolution, then uses half and quarter dimensions for the wide layers. It returns to full resolution for the decoder, RGB state and material response. It shares the final kernel conversion with Fresco. Odd sizes use replicated padding cropped back to the original extent. **Glint** keeps Ochre's entire graph. During training only, a [frozen Fresco teacher](../training/distill.py) runs on the two noise draws in the same training batch. Its two predicted high-frequency bands in log RGB are averaged after dropping two startup frames. The student learns this shared structure with less weight where the teacher disagrees with the high-spp training target or with itself across draws. All original losses stay active. The extra term has weight 6 during optimization and is excluded from validation selection. The teacher never runs on test inputs during training.

```bash
bash rill/full_grid.sh fresco
bash rill/full_grid.sh atrium
# Use the validation-selected Fresco checkpoint at rill/work/fresco.pt
bash rill/full_grid.sh glint
python -m rill.studies.common_edges rill/results/fresco_look/shared.csv rill/work/{ochre,fresco}.pt --controls
```

## Equal extra weights versus better history sampling

[Profiles](../results/capacity/profiles.csv) · [Motion](../results/capacity/rings_pan.csv) · [Frosted outline](../results/capacity/glass.csv) · [Tissue](../results/capacity/regions.csv) · [Rigid validation](../results/capacity/rigid.csv)

| Model | One-pixel step ↑ | Lost ↓ | Wander px ↓ | Rim random RMS ↓ | Pan glass fine / medium ↑ | Bell fine ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Ochre | .535 | 13.9% | .363 | .076 | .334 / .675 | .124 |
| Forge | .533 | 14.4% | .373 | .078 | .354 / .707 | .113 |
| Vault | .537 | 13.9% | .360 | .072 | .340 / .684 | .126 |
| Sieve | .715 | 11.6% | .380 | .088 | .390 / .731 | .177 |
| ReLAX | .899 | 11.5% | .298 | .053 | .505 / .852 | .286 |
| RR | .683 | 3.4% | .239 | .047 | .490 / .952 | .388 |

The additional 173,132 weights in either decoder hardly change the central step. Sieve adds only 16 weights, though it performs more work reading and weighting each source sample. [Sieve in motion](../compare.html#glassrings/sieve/fresco) recovers a strong step and more fine detail inside the bell. Its one-pixel contrast even exceeds RR, but it loses more than three times as many edges and wanders more. Its random component is 33% higher than Fresco's. The result supports separating history samples before mixing, provided the network can reduce motion-dependent errors at the same time. The [motion-input study](motion_inputs.md) measures one way to provide the missing information.

## Results of the smaller alternatives to Fresco

[Moving rings](../compare.html#glassrings/atrium/fresco) · [Atrium, Lattice and Glint](../results/native_path/profiles.csv) · [Kiln and Mosaic](../results/basis/profiles.csv) · [Rigid validation](../results/native_path/rigid.csv) · [Strand breakdown](strands.md)

| Model | Gallery p50 / p95 ms | Lightwell p50 / p95 ms | Central step ↑ | Lost ↓ | Wander px ↓ | Random rim RMS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [Glint](../results/glint/deployment.json) | 3.910 / 3.995 | 3.927 / 3.943 | .525 | 14.4% | .356 | .069 |
| [Lattice](../results/lattice/deployment.json) | 5.007 / 5.094 | 5.067 / 5.111 | .625 | 13.2% | .369 | .076 |
| [Mosaic](../results/mosaic/deployment.json) | 5.177 / 5.255 | 5.213 / 5.288 | .633 | 13.3% | .361 | .080 |
| [Vault](../results/vault/deployment.json) | 6.341 / 6.445 | 6.443 / 6.505 | .537 | 13.9% | .360 | .072 |
| [Sieve](../results/sieve/deployment.json) | 6.796 / 6.943 | 6.963 / 7.046 | .715 | 11.6% | .380 | .088 |
| [Atrium](../results/atrium/deployment.json) | 11.960 / 12.229 | 12.033 / 12.243 | .573 | 19.6% | .340 | .071 |
| [Forge](../results/forge/deployment.json) | 20.725 / 21.326 | 20.996 / 21.333 | .533 | 14.4% | .373 | .078 |
| [Kiln](../results/kiln/deployment.json) | 23.921 / 24.833 | 24.030 / 25.125 | .698 | 13.3% | .385 | .084 |
| [Fresco](../results/fresco/deployment.json) | 25.756 / 26.711 | 25.878 / 26.859 | .551 | 19.0% | .327 | .066 |

These are FP16 engine timings. Quality columns are from full 512 sequences. Wander here includes every visible pair for that method and therefore differs from the matched-subset experiment above. Count missing edges alongside it. The [pan](../results/native_path/rings_pan.csv) and [glass](../results/native_path/glass.csv) probes use different masks.

- **Where the teacher helps.** Glint trades .010 central contrast against Ochre for a drop in random variation from .076 to .069. The four-frame mirror residue moves only from .238 to .233, well short of Fresco's .173. Average random variation across four held-out rigid clips likewise improves from .0503 to .0467. Glint has Ochre's inference graph. Its timing difference from Ochre is too small to treat as a genuine speedup.
- **Which samples matter.** Lattice improves the central step and gives .380 / .715 fine / medium glass transfer in motion. It preserves Ochre's .076 random rim variation, though wander is slightly higher. The 16-scene medium contrast of .603 is between Ochre (.584) and Sieve (.620). Mosaic reaches similar step contrast but spends more time and loses part of the temporal benefit. Combining Sieve and Forge into Kiln leaves the jitter problem and costs more than three times as much as Sieve.
- **What Atrium buys.** Moving silhouette transfer is .443 against .417 for Fresco with nearly identical aggregate jitter (.092 and .091). Four-frame mirror residue falls to .132. On held-out rigid clips the two have similar mean tracking error (.0416 and .0414). Atrium has a larger negative bias in the Medusae bell (−.138 versus +.014), a lower moving glass score (.386 / .747) and a larger flat-region bias over the suite. Being willing to accept slower lighting response does not excuse a persistent color error. [Earlier validation and checkpoints](../results/atrium/training.jsonl) cover four intervals through update 1,600. The shell wrapper exited after training when its source changed. The best file at update 1,200 was recovered and checked against the complete validation log before evaluation.

The 10 ms limit excludes Atrium, Forge, Kiln and Fresco. The follow-up [Linen](../thin.py) keeps Atrium's outer grid and reduces the first two context convolutions and the final hidden decoder width to 16. The deeper layers retain their width. Channels are selected by weight norm with matched indices on residual branches. Its initial training starts from the same Crest parent as Atrium. Gauze and Wick then refine the same Linen checkpoint with the same teacher and optimization settings. See [training](../clarity.sh) and the [main archive additions](archives.md#luminous-curves).

## Can a narrower Atrium meet the budget?

[Compare the pan](../compare.html#glassrings/gauze/fresco) · [Native rings](../compare.html#rims/linen/atrium) · [Glass outline](../compare.html#study14/wick/gauze) · [Neon and walls](walls.md#what-changed-when-the-training-archive-grew) · [Motion diagnostics](../results/clarity/rings_pan.csv) · [Profiles](../results/clarity/profiles.csv)

All three reduced models have 145,043 weights. Linen trains for 1,600 updates with the immediate target used for Atrium. Gauze and Wick each get 1,600 more updates from the same validation-selected Linen checkpoint with learning rate .000105, seed 24171 and 24 frames per training window. Both switch to the delayed target, add Fresco supervision with weight 4 and emphasize stability. In [the objective](../train.py) the photo coefficient falls from 1.25 to .4 and the low-frequency quiet-motion coefficient falls from 10 to 7.5. Independent-draw difference, mottle, tracked error, sparkle, medium contrast, track stability and contour profile get more weight. The validation objective changes with this recipe. Compare Gauze with Wick using the same weights. Use common external diagnostics when comparing with the parent. All three reached their lowest validation score at their own update 1,600.

| Network | Gallery p50 / p95 ms | Lightwell p50 / p95 ms | Central step ↑ | Lost ↓ | Wander px ↓ | 1080p random rim RMS ↓ | 1080p glass fine / medium |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Linen](../results/linen/deployment.json) | 8.837 / 9.021 | 8.925 / 9.021 | .492 | 14.6% | .343 | .0293 | .415 / .517 |
| [Gauze](../results/gauze/deployment.json) | 8.829 / 9.013 | 8.867 / 9.011 | .495 | 17.2% | .337 | .0301 | .455 / .568 |
| [Wick](../results/wick/deployment.json) | 8.845 / 9.031 | 8.879 / 9.033 | .481 | 14.2% | .348 | .0327 | .401 / .493 |
| Atrium | 11.960 / 12.229 | 12.033 / 12.243 | .573 | 19.6% | .340 | .0304 | .590 / .724 |

Narrowing the outer layers brings the engine under 10 ms but gives up central contrast and the definition of the frosted glass. Gauze reduces [constant-light noise and sensitivity to rapid relighting](lighting.md#slower-relighting-in-the-reduced-native-models). It also reduces wall noise. Four-frame mirror residue rises from .205 in Linen to .231 in Gauze and .237 in Wick. At frame 79 in the [native Alley measurement](../results/native_larger/native_blue.csv), none of the 48 tiles classify as blue in Gauze, Wick, ReLAX or RR, compared with 20 in Linen and 23 in the reference. This missed reflection is acceptable under the stability preference. Moving silhouettes and noise remain the stronger reasons to choose another model. The [time shortlist](../shortlist.md) separates these priorities.

```bash
bash rill/thin.sh linen
# Use the validation minimum from Linen for both refinements.
bash rill/clarity.sh gauze linen
bash rill/clarity.sh wick linen
```
