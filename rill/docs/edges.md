# Which pixels form a clean boundary?

[Compare the moving rings](../compare.html#glassrings/calm/nrd-relax) · [Lightwell at 1080p](../compare.html#study14/ripple/calm) · [History experiments](lighting.md)

## A three-pixel match can hide a one-pixel miss

[The profile test](../studies/edge_profiles.py) measures horizontal and vertical cuts across the moving ring surface in frames 73–85 of Mirror Gallery. It uses two independent 1-spp inputs, each warmed from frame zero. The primary material mask defines the crossing. Orient each eight-pixel cut from outside to inside. Require four consecutive pixels per material side, nonzero motion, a strong reference step and a localized, sign-consistent reference profile. This leaves 10,066 cross-sections per render. These include slanted edges. They are axis-aligned measurements in pixel units, not widths perpendicular to the contour.

* **One** and **Three** divide the sum of signed steps by the same sum for the reference. One compares the two pixels at the material boundary. Three spans one extra pixel on each side. All profiles contribute, including those with reversed output gradients.
* **Lost** includes a reversed step or less than 20% of the reference three-pixel step. On the surviving profiles, use the positive, correctly oriented part of the seven adjacent pixel differences as weights. **Position error** measures the absolute displacement of their centroid from the reference centroid. **Width** is their standard deviation. A real specular highlight can contribute multiple peaks.
* **Wander** takes the absolute frame difference in the signed position error. Use the first inside pixel's backward vector, match a reference crossing within 1.5 pixels of the same axis, orientation and contrast sign, and require both estimates above the visibility threshold. Counts therefore vary by method. Read lost rate and wander together. Neither the two path draws nor neighboring cuts are independent scene-level replicates.

[Profile results](../results/temporal/profiles.csv) · [Full moving mask](../results/temporal/rings_pan.csv)

| Model | One ↑ | Three ↑ | Lost ↓ | Position error ↓ | Width | Wander ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 1 | 1 | 0% | 0 | .874 | 0 |
| DLSS RR | .683 | .839 | 3.4% | .293 | .772 | .239 |
| NRD ReLAX | .899 | .698 | 11.5% | .324 | .684 | .298 |
| Veil | .442 | .609 | 14.6% | .567 | 1.051 | .363 |
| Silk | .421 | .588 | 14.0% | .566 | 1.049 | .329 |
| Crest | .467 | .667 | 12.5% | .584 | 1.084 | .374 |
| Ripple | .483 | .691 | 12.4% | .559 | 1.084 | .376 |
| Calm | .476 | .685 | 12.2% | .573 | 1.076 | .372 |
| Tide | .482 | .694 | 12.0% | .575 | 1.076 | .374 |

ReLAX concentrates the visible contrast in a narrow step. RR recovers more contrast across the entire profile, loses fewer steps and moves more consistently. The single-pixel number alone would put ReLAX first. Calm nearly matches ReLAX at three pixels while losing almost half the central step compared to it. Its random component of moving rim error is .086 versus .053 for ReLAX and .047 for RR. The wider, displaced response and spatial noise both matter.

## What happens away from the rings?

| Method | Lightwell pan fine / medium | 1080p fine / medium | Medusae bell fine / signed bias |
|---|---:|---:|---:|
| RR | .490 / .952 | .860 / .916 | .388 / +.087 |
| ReLAX | .505 / .852 | .875 / .887 | .286 / +.041 |
| Crest | .272 / .632 | .561 / .693 | .150 / +.171 |
| Weft | .274 / .635 | .566 / .698 | .151 / +.174 |
| Ripple | .306 / .667 | .680 / .738 | .227 / +.125 |
| Calm | .264 / .594 | .556 / .681 | .142 / +.301 |

[Glass at 512](../results/temporal/glass.csv) · [Native Lightwell](../results/temporal/native14.csv) · [Bell and paving](../results/temporal/regions.csv) · [Unseen glass training-family clips](../results/temporal/held.csv)

Ripple's cubic history improves moving glass and Medusae compared with bilinear Crest. It lowers fixed pavement transfer in the [controlled probe](lighting.md) and its moving ring wander remains high. Overlapping the context decoder in Weft makes little difference. Tide's history diverges after the short native test, as documented in [the state audit](lighting.md#what-calm-fixed-and-what-it-missed).

## Approaches under test

The first group isolates two changes relative to Crest. Ledge adds a [paired RGB loss](../train.py) with weight 1.65. It uses the training reference to find supported steps in either orientation, checks the immediate one-pixel and wider three- and five-pixel changes, charges signed bias along the contour, then also charges local errors and disagreement between independent draws. Inlay adds a learned, spatially varying gain from the context path on eight native features. The initial gain is zero. Bezel adds cubic history to Inlay. All three use the Crest data, seed, length and parent.

The second group tests a different [reconstruction operation](../surf.py). A learned kernel assigns normalized weights to the center and its eight immediate neighbors at every full-resolution pixel. The logits come from both a stride-one convolution and decoded context. The same weights mix the three linear HDR channels. There are no normal thresholds, precomputed boundary masks, test materials or hand-set temporal gates at inference. Shoal selects from reprojected history before the recurrent update, carrying its coverage along with it. Strand selects from newly estimated RGB only for display. Cove is the matched pointwise control. Each starts from Calm, trains for 1,600 updates with 24-frame windows and uses the same paired profile loss, a reduced 1.55 track weight and the slow synthetic gain targets. This makes the comparison within this group more informative than comparing directly to Ledge.

The silhouettes, named scenes and vendor outputs are diagnostic only. All selection uses separate validation clips. Historical 16-scene results and corrected replays have separate files.

```bash
bash rill/refine.sh ledge inlay bezel cove shoal strand
python -m rill.studies.edge_profiles "$RUN/profiles.csv" rill/work/{veil,crest,silk,ripple,calm,tide}.pt --controls
```


### Matched runs

| Method | One ↑ | Three ↑ | Lost ↓ | Position error ↓ | Wander ↓ |
|---|---:|---:|---:|---:|---:|
| Brook | .481 | .688 | 13.0% | .575 | .377 |
| Still | .436 | .630 | 18.0% | .611 | .364 |
| Haven | .440 | .636 | 18.1% | .618 | .362 |
| Ledge | .457 | .660 | 12.5% | .582 | .366 |
| Inlay | .457 | .659 | 12.5% | .582 | .367 |
| Bezel | .470 | .680 | 12.3% | .556 | .368 |

[Brook, Still and Ledge](../results/surface/light_profiles.csv) · [Haven, Inlay and Bezel](../results/surface/edge_profiles.csv)

Brook trains on longer windows without the stronger stability objective. Still and Haven reduce wander slightly on surviving edges but lose many more steps. Ledge's emphasis on RGB steps alone reduces wander slightly versus Crest and fails to sharpen the central gradient. Modulating the native features in Inlay barely changes that outcome. Bezel improves localization while staying far below ReLAX's .899 central step. None of these is a sufficient fix.

## Which material edges are missing in training?

I ran a [separate audit](../datasets/guide_audit.py) on the paired data, the held-out windows, procedural examples and test archives. Select five frames per crop or per 30-frame block. Average the three log-normalized channels. Inspect adjacent pixels in either direction at positive depth, with a roughness jump above .012, a depth change over 2% of the nearer distance, a three-pixel step over .2 and a same-signed central change over 35% of that step. Require motion above .5 pixels on one side and a motion difference over .35 pixels between the sides, using the largest absolute component.

For those cuts with a change above .15 in at least one albedo channel, compare the RGB step in log radiance to the step in log(albedo + .03). “Same direction” means a positive dot product. The cosine measures how closely the step vectors agree, weighting each cut equally. These are counts of sampled crossings. They are sensitive to image scale, camera speed and the chosen thresholds.

| Source | Moving steps per 10,000 pairs | Colored steps | Same direction | Mean cosine |
|---|---:|---:|---:|---:|
| Original training windows with motion overlay | 21.82 | 135,500 | 66.5% | .334 |
| Original validation | 44.18 | 27,249 | 66.1% | .308 |
| New glass training | 48.12 | 10,595 | 1.6% | −.897 |
| New glass validation | 44.91 | 2,532 | 5.6% | −.779 |
| Synthetic bands | 120.12 | 93,203 | 54.6% | −.063 |
| Mirror Gallery | 20.39 | 20,912 | 52.2% | .167 |
| Lightwell | 4.13 | 4,305 | 74.5% | .462 |
| Lantern Alley | 9.46 | 3,416 | 23.4% | −.365 |
| Medusae | 126.39 | 131,318 | 93.8% | .821 |

[Train and validation counts](../results/surface/orientation_train.csv) · [Evaluation counts](../results/surface/orientation_test.csv) · [Additional paired material examples](../results/surface/pigment.csv)

The original crops cover moving edges at the rate found in Mirror Gallery. They have far fewer than Medusae. The earlier synthetic bands supply density, but their random albedos often have little relationship to the observed color. A glass material can legitimately be brighter than a colored wall behind it while having zero diffuse albedo. The negative correlations on rendered glass and paving make a fixed albedo boost a poor default.

I added an on-demand [shared-light material family](../training/materials.py) to the procedural slot. It reduces band spacing, keeps random motion and partial coverage, and puts two painted surfaces under common incident light with a varying reflected component. It retains cases where the effect moves behind unchanging primary guides. Independent path draws still sample the same expected foreground/background mixture. The new family has 83.9 strong moving steps per 10,000 pairs and mean cosine .947 in the 64-window CPU check. Its strong correlation is deliberate. These are synthetic training samples, generated in memory. They use no test imagery, paths, motion or geometry and do not replace the original path-traced archives.

The paired comparison from Calm uses Cove as its control. Pigment changes the generic material slot, Etch keeps the original data and learns a signed response to local log-albedo contrast. Tint uses both. The Etch and Tint decoder predicts three gains from context, initialized to zero. A bounded gain can invert or ignore a guide edge. Its effect stays out of recurrent state. The training RNG progression and number of rays match the control. This comparison addresses a specific data gap and is separate from the primary historical table.


## Where does the central step go?

I [intervened on one input](../studies/edge_inputs.py) at a time during the same Mirror Gallery pan. Run the normal recurrent sequence from frame zero for both seeds. At frames 72–85, read out the altered frame using the normal incoming state. Only the normal model advances history. This keeps error accumulation out of the intervention. All privileged material IDs and references stay inside this evaluation. [Per-method results](../results/surface/intervention.csv) cover Crest, Calm, Still and Bezel.

| What Crest receives on this frame | One ↑ | Three ↑ | Lost ↓ | Position error ↓ | Wander ↓ |
|---|---:|---:|---:|---:|---:|
| Unchanged | .466 | .667 | 12.5% | .584 | .374 |
| Zero history | .449 | .685 | 17.6% | .572 | .626 |
| Current four-ray mean | .553 | .746 | 7.8% | .515 | .413 |
| Current reference as input | .645 | .804 | 2.9% | .410 | .279 |
| Previous reference as history RGB | .667 | .838 | 4.5% | .395 | .366 |
| Manually prewarped, bilinear | .466 | .667 | 12.5% | .584 | .374 |
| Manually prewarped, nearest | .482 | .672 | 13.2% | .577 | .381 |
| Restrict bilinear taps to the same side | .597 | .712 | 10.8% | .544 | .405 |
| Supply the exact current reference in aligned RGB | .873 | .967 | .8% | .191 | .222 |

The manual bilinear path is a control for the extra identity resampling. It matches Crest at displayed precision. Bezel normally uses cubic interpolation, so its manually bilinear rows have a different baseline. For the material experiment, keep only taps with matching ring membership and renormalize them if more than 1% of the support survives. Otherwise clear the unavailable state. This procedure also affects the non-RGB state. It has access to a test-specific mask and is never part of a candidate.

History helps chiefly with stability in this comparison. With no history, the single-pixel step drops less than two points and wander increases 67%. Removing cross-boundary samples improves the step by 28% relative to Crest. Wander rises by 8%. Nearest sampling alone does little. The two clean-input rows show remaining sensitivity to both estimates. The final row deliberately leaks the current solution into the state as a diagnostic of the readout's capacity. It is not a deployable method or a measured upper bound.

### Learning the correspondence

Anchor, Keel and Splice share Pigment's data, parent, seed and losses. They change how history is fetched. [Implementation](../surf.py) · [Recipes](../refine.sh)

* **Anchor** projects eight material and geometry channels to a learned scalar between −1 and 1. Alongside RGB it stores that scalar and the product of the scalar with RGB. One bilinear reprojection provides the sufficient sums for weighting each source by 1 + current scalar × source scalar. Normalize support above geometric coverage and leave weak support attenuated. The update sees both the resulting RGB and the remaining coverage. This uses ten full-resolution channels. The single scalar may be insufficient to distinguish several neighboring surfaces.
* **Keel** uses a learned 3 × 3 neighborhood and predicts a continuous shift of up to a pixel per axis before the history fetch. The output layer starts at zero. Its history stays at six channels. There are no explicit object labels.
* **Splice** combines the learned shift and the learned scalar correspondence. All three use ordinary PyTorch layers. Neither a test mask nor the privileged diagnostic scores enter training.

```bash
python -m rill.studies.edge_inputs "$RUN/intervention.csv" rill/work/{crest,calm,still,bezel}.pt
python -m rill.datasets.guide_audit "$RUN/guide_train.csv" --train "$BANK" --overlay "$RUN/flow_repairs.npz"
python -m rill.datasets.guide_audit "$RUN/guide_test.csv" --test "$EV"
bash rill/refine.sh pigment etch tint anchor keel splice
```

## What changes when the network learns its own local filter?

[Cross sections](../results/surface/gather_profiles.csv) · [Paired moving masks](../results/surface/rings_pan.csv) · [Native Lightwell](../results/surface/native14.csv) · [Medusae](../results/surface/regions.csv) · [View the moving rings](../compare.html#glassrings/strand/cove)

The three continuations of Calm use the same seed and objective. Cove provides the control. Shoal filters incoming history and coverage using a learned 3 × 3 kernel. Strand filters the outgoing display and leaves memory alone. The extra local weights begin close to the identity. The kernel is positive and normalized. It can select a neighbor or suppress noisy samples. It cannot reconstruct contrast outside the range of its inputs.

| Model | One ↑ | Three ↑ | Lost ↓ | Wander ↓ | Ring random RMS ↓ | Native glass fine ↑ | Bell bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cove | .452 | .659 | 12.72% | .355 | .0712 | .513 | +.343 |
| Shoal | .445 | .658 | 12.84% | .356 | .0719 | .496 | +.350 |
| Strand | .439 | .656 | 12.53% | .357 | .0706 | .473 | +.363 |
| ReLAX | .899 | .698 | 11.5% | .298 | .0533 | .875 | +.041 |
| RR | .683 | .839 | 3.4% | .239 | .0468 | .860 | +.087 |

The small reduction in random error with Strand comes with a lower central step, softer glass and more bell bloom. The three models differ by at most .002 pixels of wander on this pan. Increasing the filter cost has little justification. These measurements used the original training windows with the earlier sparse correction. They do not measure the effect of [the full archive repair](repair.md).

## Can the representation of stored RGB preserve a material boundary?

A spatial interpolation between the bright and dark sides of a painted surface mixes reflectance as well as illumination. Flint learns three positive scales from albedo, normal, log depth and roughness through a 1 × 1 convolution. It divides each linear HDR channel by its scale on the way into memory, interpolates the stored values and restores the current scale on read. Each log scale is bounded to ±1.2. The six-channel state and the single backward lookup are unchanged in size. Zero weights reproduce the parent exactly. The network can ignore the material or learn a negative response when diffuse color is uninformative. There is no division by a raw diffuse value.

Cliff, Mesa and Flint start from Crest. All three keep the track-stability weight of 1.55 but restore the shorter pulse targets and standard pixel and patch-color penalties. We need to distinguish the effect of the [real rigid examples](../datasets/rigid_clips.py) from a change to the recurrent state. Cliff uses the corrected base data and the earlier glass supplement, Mesa also inserts a new rigid sequence into the third slot of 65% of batches, and Flint adds the learned scale on that same sample schedule. Model selection uses only the corrected validation windows. No test frame enters a training loss.

## Displaying the material correction

[Ring profiles](../results/swatch/profiles.csv) · [Jitter](../results/swatch/rings_pan.csv) · [Lightwell](../results/swatch/glass.csv) · [Body and spill](../results/swatch/regions.csv) · [View Tint and Cove](../compare.html#glassrings/tint/cove)

| Model | One ↑ | Three ↑ | Lost ↓ | Wander ↓ | Ring random RMS ↓ | Glass fine / medium ↑ | Bell bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cove | .452 | .659 | 12.72% | .355 | .0712 | .262 / .593 | +.343 |
| Pigment | .453 | .659 | 12.41% | .352 | .069 | .267 / .595 | +.352 |
| Etch | .547 | .670 | 13.73% | .353 | .068 | .313 / .628 | +.336 |
| Tint | .554 | .671 | 13.15% | .352 | .066 | .314 / .638 | +.345 |

Tint gains 22.6% relative to Cove on the central step. Etch gets most of that gain with the original synthetic data. Changing the data alone does little. Error in step position stays near .57 px and more edges fall below the visibility threshold for both learned corrections. Fine Lightwell transfer in the 512 pan rises by 20% relative to Cove. It is still well below RR (.490) and ReLAX (.505).

The [constant-light response](../results/lighting/tint/steady.csv) gives a frame-change RMS of .00858, versus .01518 for Calm and .01034 for Cove. The best-fit [pavement lag](../results/tint/pavement.csv) is nine frames. The blue highlight has disappeared on frame 79. Bell bias is worse than for Crest (+.171). Tint is useful to isolate the sharpness gain, but it does not replace Veil for animation.

The 512 comparison panels share identical reference and control pixels across these studies. The individual native Lightwell runs do not. Although they use the same scene configuration, the observed reference and control rasters differ. Restrict conclusions from the per-study native tables to the controls run alongside each candidate. The viewer must use a single shared render for any cross-group native comparison.

## Correspondence results

[Profiles](../results/registration/profiles.csv) · [Lightwell](../results/registration/glass.csv) · [Jitter and contrast](../results/registration/rings_pan.csv) · [Visual comparison](../compare.html#glassrings/splice/pigment)

| Model | One ↑ | Three ↑ | Lost ↓ | Wander ↓ | Pan glass fine ↑ | Fixed-light frame RMS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Pigment | .453 | .659 | 12.41% | .352 | .267 | .00933 |
| Anchor | .460 | .661 | 12.45% | .351 | .279 | .00952 |
| Keel | .453 | .663 | 12.28% | .352 | .263 | .00945 |
| Splice | .461 | .665 | 12.26% | .351 | .278 | .00962 |

Moving the lookup, tagging the history or doing both has little effect on the measured edge position. All three still have around ten frames of fitted pavement lag and a bell bias of +.36. The [four-frame residual](../results/splice/reflections.csv) in the mirror is .221 for Splice versus .219 for Pigment. These mechanisms do not recover the sharp steps seen in the privileged material-mask experiment. One learned scalar tag provides only a small amount of information about multiple possible neighboring materials. The shifts were trained without corrected moving-camera data. These tests cannot establish a general limit on learned correspondence.

## Moving edges after the archive correction

The [repaired-window audit](../results/transport/coverage.csv) uses the same sampling, frames and thresholds as the [earlier audit](../results/surface/orientation_train.csv). With current guides, run `python -m rill.datasets.guide_audit rill/results/transport/coverage.csv --train "$BANK"`. The earlier command with `--overlay` only works for an original bank.

| Data | Moving steps | Per 10,000 pairs | Colored steps | Same direction | Mean cosine |
|---|---:|---:|---:|---:|---:|
| Original training with hold patch | 184,367 | 21.82 | 135,500 | 66.5% | .334 |
| Repaired training | 168,569 | 19.95 | 124,645 | 65.7% | .321 |
| Original validation | 35,272 | 44.18 | 27,249 | 66.1% | .308 |
| Repaired validation | 30,901 | 38.71 | 26,191 | 65.9% | .309 |
| New rigid training | 13,610 | 53.16 | 10,752 | 51.7% | .039 |
| New rigid validation | 3,504 | 54.75 | 3,172 | 54.9% | .100 |

Repair reduces the number of qualifying training edges by 8.6% and validation edges by 12.4%. This measures a net change in eligibility. Camera parallax can create relative movement even with stationary objects. All 16 new training sequences contribute moving steps, with 2.66 times the density of the corrected base windows. Their weak average correlation between albedo and radiance is close to neutral. They help cover mixed materials but leave a shortage of high-contrast, strongly colored fine structures.

### What changed with motion examples and material scaling?

[Central profiles](../results/transport/profiles.csv) · [Paired draws](../results/transport/rings_pan.csv) · [Glass outline](../results/transport/glass.csv) · [Medusae](../results/transport/regions.csv) · [Compare Flint and Mesa](../compare.html#glassrings/flint/mesa)

| Model | One ↑ | Three ↑ | Lost ↓ | Wander ↓ | Ring random RMS ↓ | Glass fine / medium ↑ | Bell bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cliff | .473 | .679 | 12.63% | .363 | .077 | .263 / .613 | +.256 |
| Mesa | .472 | .679 | 12.52% | .367 | .080 | .267 / .619 | +.218 |
| Flint | .483 | .682 | 12.09% | .365 | .079 | .265 / .620 | +.213 |

On the pan the extra rigid training examples have little effect on central ring contrast. The clearest change is reduced overbrightness inside the Medusae bell. Learned material scaling on the same data raises the one-pixel step by .011 and lowers lost profiles by .43 percentage points. Neither intervention improves wander over Cliff. No model in this group recovers the blue pavement patch at frame 79. All three have three frames of fitted delay. The [120-frame glass rollout](../results/transport/drift.csv) ends with display bias between −.066 and −.060. The stored channels in Flint encode scaled color, so read the displayed brightness for comparison.

These are matched continuations from a shared checkpoint, one training seed each. The differences between these runs and older experiments include changes in objectives, sampling, seed and initialization. They cannot establish the isolated effect of replacing the original archives.

### Shared native evaluation and engine validation

[Shared Lightwell capture](../results/native_all/native14.csv) · [Compare at native resolution](../compare.html#study14/ochre/dlss-rr) · [Engine replay](../results/repaired/parity.csv)

I ran 36 models on one identical 12-frame native Lightwell capture. On the final glass contour, fine and medium transfer were .508 and .573 for Veil, .563 and .686 for Crest, .663 and .717 for Ochre, .664 and .720 for Topaz, .879 and .920 for RR, and .899 and .893 for ReLAX. This is a shared short native test, separate from the long 512 pan. The viewer uses its common sheet across model groups.

On the two 1080p timing clips with resident inputs, FP16 TensorRT medians were 3.35–3.42 ms for Calm, 3.95–3.96 ms for Ochre and 4.65–4.69 ms for Topaz. Timing uses 40 repetitions of 12 frames per scene after three warm-ups. The repeated clip cannot establish long-term temporal stability. See [measurements for each model and backend](../results/repaired/expanded_means.csv).

The two bicubic models failed the engine agreement check on Lightwell. Ripple's maximum per-frame mean absolute log(1 + RGB) difference was .00384 and Bezel's was .00392 against a tolerance of .002. Even supplying identical incoming states yielded .00254 and .00253 in the [independent replay](../studies/engine_parity.py). Their eager bilinear and cubic variants differed by at most .000116 under the same conditions. The mismatch cannot be explained solely by feeding a divergent state back in or by switching to ordinary bilinear sampling. The other five replayed plans stayed within .000106 over both clips. I isolated the two failed plans under `results/cache/prism/failed-parity`. The table leaves those TensorRT fields empty. The benchmark now publishes a plan only after all clips pass.

## Comparing visible steps

Fresco recovers fewer of the reference steps than Ochre. Its lower wander could partly reflect which edges are left. A [paired check](../studies/common_edges.py) restricts both methods and the two vendor controls to the same visible samples. Width and wander still improve for Fresco on 10,809 shared pairs. See [the common-support results](capacity.md#which-improvements-are-real) alongside the loss rate for all 20,132 profiles. The [strand probe](strands.md) uses a separate design because a line one pixel wide has two edges, and the ring profile requires four same-material pixels on each side.
