# Medium-scale edge contrast

[Lightwell at 1080p](../compare.html#study14/crestcontrol/crest) · [Lightwell pan](../compare.html#pan/crest/dlss-rr) · [Moving rings](../compare.html#glassrings/lustre/crest) · [Blue reflection](../compare.html#glassalley/crest/veil) · [Medusae](../compare.html#crop16/crest/veil)

## Is a sharper outline also a cleaner one?

**Crest gives a clearer glass outline. It makes the moving rings noisier.** On the stationary Lightwell outline it reaches ReLAX's medium contrast, but the fine structure and the moving outline are still much weaker. Keeping the same architecture lets us measure how far supervision alone takes us.

Crest and CrestControl start at Lustre. Each uses the same seed 25143, paired 1-spp draws, corrected held-camera motion, rendered glass mix and 1,600 updates on 20-frame windows. The [training recipe](../refine.sh) keeps the bank on the host. The peak PyTorch allocation fell to about 4.42 GB. Both runs selected step 1,200 on their own validation objectives. Absolute objective values cannot be compared. Neither test images nor vendor predictions enter training.

Crest adds one [loss](../train.py) with weight .65. Work in the mean of the three exposure-normalized log channels. Subtract an 11 × 11 average from a 3 × 3 average, ignoring padding. In overlapping 8 × 8 windows with stride four, project the mean prediction error across both noisy realizations onto the reference band. Penalize both signs of that projection, residual energy and disagreement between realizations. A .04 log-amplitude floor limits the influence of nearly flat windows. A misplaced halo still contributes error even if the total edge amplitude is right. This adds no inference operations or state.

### Validation

The [independent diagnostic](../studies/contrast.py) measures band amplitude by projection onto the reference. One is perfect gain. Error measures the RMS difference of the mean prediction from the target. Residual removes the fitted gain first. Random RMS comes from the disagreement of the two draws divided by √2. Jitter measures the absolute change in mean error after reprojection with the provided motion. It includes disocclusions. Use frames 4–15, exclude a six-pixel margin and require absolute reference band response at least .04. The window for train_v2_083 has no eligible pixels and remains in the table with no score. Average the other 21 windows equally.

| Model | Gain | Error | Residual | Random RMS | Jitter |
|---|---:|---:|---:|---:|---:|
| Veil | .8849 | .0771 | .0710 | .0377 | .0352 |
| Lustre | .8669 | .0792 | .0715 | .0360 | .0360 |
| CrestControl | .8610 | .0783 | .0708 | .0369 | .0359 |
| Crest | .8724 | .0751 | .0690 | .0397 | .0357 |

[Selected checkpoints](../results/medium/validation.csv) show higher gain for Crest in 18 of 21 clips compared with the matched control. At the [last update](../results/medium/matched.csv) the win count was 16 of 21 but mean gain only changed from .8709 to .8733. The lower RMS error persisted (.0788 to .0755), as did the increase in random variation (.0370 to .0397). The [four extra glass clips](../results/medium/held.csv) went from .807 to .813 medium contrast and .1059 to .1081 jitter.

### Test results at 1 spp

| Model | Glass hold | Glass pan | Native glass | Native fine | Ring contrast | Ring jitter ↓ | Random RMS ↓ | Bell contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Veil | .561 | .486 | .573 | .499 | .293 | .0975 | .0829 | .447 |
| Lustre | .636 | .599 | .635 | .507 | .300 | .0955 | .0702 | .403 |
| CrestControl | .641 | .598 | .641 | .512 | .309 | .0962 | .0753 | .405 |
| Crest | .669 | .632 | .665 | .525 | .326 | .0999 | .0879 | .443 |
| ReLAX | .665 | .852 | .891 | .846 | .435 | .0981 | .0533 | .565 |
| DLSS RR | .682 | .952 | .943 | .863 | .567 | .0768 | .0468 | .634 |

[Glass motion](../results/medium/glass.csv) and [native still](../results/medium/native14.csv) use the [glass protocol](optics.md#frosted-glass-in-chromatic-lightwell). The native still is a new render. The earlier Lustre study used another sample realization. Compare columns only within a table. Glass and bell use the medium band except where labeled fine. The [ring test](../results/medium/rings_pan.csv) measures moving fine detail and uses two independent 1-spp draws. On the [bell](../results/medium/regions.csv) Crest restores some contrast but 53.1% of the region is bright against RR's 29.6%. On the [paving](../results/medium/pavement_frames.csv), 22 of 48 tiles are blue at frame 79 against 26 in the reference. [Color error](../results/medium/pavement.csv) during the pan is .324 stops.

The [comparison table](../results/comparison.csv) also reports mid_contrast for the whole frame. This older diagnostic uses 3 × 3 minus 7 × 7 blur on weighted log luminance. Columns ending in 13_16 average only the four [unaffected focus scenes](archives.md). The full-suite columns use the historical test captures.

## Timing and stronger supervision

On the RTX 3090 Crest took 3.325 and 3.379 ms median for the 1080p Mirror Gallery and Lightwell clips with FP16 TensorRT. The matching control took 3.379 and 3.429 ms. Eager PyTorch took 7.07–7.21 ms for Crest. Each clip includes 480 timed frames. [Crest timing](../results/crest/latency.json) · [Control timing](../results/crestcontrol/latency.json)

Chisel used the GlazeFlow recipe from Veil with loss weight 2.25, a host training bank and 2,400 updates. On [21 eligible validation windows](../results/medium/chisel_validation.csv) its gain was .8895 against .8850 for GlazeFlow. Error fell from .0778 to .0721, while random RMS rose from .0343 to .0406. That tradeoff argues against simply increasing the weight to clean up moving edges. Chisel took 3.367–3.427 ms compiled. Its working files and full comparison results remain on the server.

[Direct traces of the installed RR and edge perturbations](rr_study.md)
