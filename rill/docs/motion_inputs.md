# Motion features for the native and context encoders

[Project log](../../docs/04_rill_research_log.md) · [Earlier motion input test](optics.md#training-record) · [Encoder](../velocity.py) · [Training recipe](../motion_inputs.sh) · [Training-only measurements](../results/velocity/motion.csv)

## Motion scale in training

The motion vectors are backward displacement in image pixels. A positive x component samples history to the right of the current pixel. Passing identical coordinates to reprojection in all experiments lets us study what information the network receives in addition to the reprojected samples.

The [audit](../datasets/velocity_audit.py) checks the source fingerprints and exact training split, then samples frames 6, 12, 18, 24 and 30 from each 32-frame window. It measures the two corrected crops of every training sequence, plus the separate glass and rigid training supplements. A boundary pixel has a roughness range above .012 in a 3 × 3 neighborhood. A moving pixel has absolute displacement above .05 on either axis. These are descriptive statistics only. Neither threshold is part of inference. This definition misses boundaries between equally rough surfaces and includes some continuous changes of material.

| Base training windows | Moving pixels | Median speed | 90th percentile | Above 4 px | Median local residual | Residual below .05 px |
|---|---:|---:|---:|---:|---:|---:|
| Interior | 33,019,424 | 1.967 | 9.44 | 29.9% | .00033 | 98.6% |
| Material boundary | 999,730 | 1.439 | 7.91 | 24.3% | .433 | 20.1% |

Speed uses the larger absolute component. The local residual is the difference from a 3 × 3 moving average, measured in the same norm. Arc clipped each component at four pixels per frame, so about one in four moving boundary locations saturated in at least one channel. In glass training, the median boundary residual is .451 px despite much slower motion. A similar subpixel sampling spread in the two base populations (.884 versus .880 median for the larger axis) suggests phase alone offers weak discrimination of boundaries. It still tells the network about blur from sampling between pixels.

## Matched trials

Each model adds eight input channels to the native 3 × 3 projection and the context encoder's 5 × 5 stride-three projection. These kernels start with the parent weights in their first 16 channels and zeros elsewhere. They can learn how to use the cues at both scales. Masking unused channels to zero keeps the trainable parameter count identical between the three trials. The RGB state and history grid are unchanged.

1. **Pace** applies the signed compression `v / (1.5 + |v|)` independently to horizontal and vertical displacement. The scale is near the median boundary speed. There is no hard saturation.
2. **Orbit** adds two quantities per axis for fractional pixel motion `f = v − floor(v)`. The symmetric term `4f(1−f)` measures the bilinear footprint. The antisymmetric term `10f(1−f)(1−2f)` distinguishes the two sides of a half-pixel and vanishes at integer crossings. Both vary continuously for negative as well as positive velocity.
3. **Shear** also supplies `r / (.4 + |r|)` per axis, where `r` is the difference between the current displacement and the local average. This exposes relative motion to a pixel even when the camera also moves. Constant translations give zero relative motion throughout the image.

Each trial uses Ochre's parent, seed, corrected long windows, immediate lighting target, 24-frame unroll and 1,600 updates. The trials have separate checkpoints and use the smallest validation objective at the four evaluation points. Test images never supply normalization constants or gradient targets. Unit tests check the expected symmetry and periodicity, behavior under constant translation, preservation of the initial parent response, nonzero gradients into both projections and checkpoint reload.

```bash
python -m rill.datasets.velocity_audit "$BANK" rill/results/velocity/motion.csv
for m in pace orbit shear
do
    bash rill/motion_inputs.sh "$m"
done
```

## Direction of time

The [training loader](../train.py) currently draws contiguous windows in chronological order. Spatial flips and axis exchange transform the corresponding components of the backward displacement. The reverse-order comparison in [the mirror metric](../studies/mirror.py) checks for energy in front of a moving reflection. It is an evaluation control. No model in this round was trained on reversed time.

A reversed sequence would need displacement **from the surface at original time t to its projection at t + 1**. The stored flow at t + 1 is defined on a different pixel grid. Negating it in place is particularly wrong near a silhouette. A future matched trial should keep the sampled radiance, per-frame guides and targets together, project the repaired world positions into the next camera, apply the actual rigid or strand displacement and recompute visibility in that direction. Camera misses need the renderer's distant-ray convention. Reset the first history and recompute any delayed lighting target after reversing. Verify the construction by reproducing the current backward flow first. Exclude unsupported motion rather than inventing correspondences. Keep the validation and test sequences chronological. This would diversify motion schedules while reusing rays, with no change to deployed inference.

## Results of the three encodings

[Moving silhouettes](../compare.html#glassrings/shear/ochre) · [Cross sections](../results/velocity/profiles.csv) · [Random variation](../results/velocity/rings_pan.csv) · [Held-out rigid motion](../results/velocity/rigid.csv) · [Glass outline](../results/velocity/glass.csv)

The earlier [Arc test](optics.md#training-record) reduced the four-frame residue from .316 for Veil to .284. Its motion channels went only to the context branch. For the new trials compare with Ochre, which shares the same schedule and parent. All three validation minima occurred at update 1,200. Use the models in order to see the incremental effect of another cue.

| Model | Gallery p50 / p95 ms | Lightwell p50 / p95 ms | Central step ↑ | Lost ↓ | Wander px ↓ | Rim random RMS ↓ | Mirror residue ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Ochre](../results/ochre/perf.json) | 3.955 / 4.053 | 3.963 / 3.993 | .535 | 13.86% | .363 | .076 | [.238](../results/ochre/reflections.csv) |
| [Pace](../results/pace/deployment.json) | 4.476 / 4.593 | 4.511 / 4.587 | .535 | 13.81% | .360 | .075 | [.239](../results/pace/reflections.csv) |
| [Orbit](../results/orbit/deployment.json) | 4.592 / 4.760 | 4.653 / 4.719 | .531 | 13.71% | .359 | .073 | [.227](../results/orbit/reflections.csv) |
| [Shear](../results/shear/deployment.json) | 4.740 / 4.888 | 4.772 / 4.838 | .528 | 13.68% | .359 | .073 | [.226](../results/shear/reflections.csv) |

The most useful addition is fractional phase. The four-frame residue in 643 vacated mirror pixels falls about 5% with Orbit or Shear. That score also falls in the reverse-time control (.080 to .069), so some of the apparent reduction may be spatial. The small gain in random stability survives an independent check on four held-out rigid clips. Their mean random RMS moves from .0503 to .0487 with Shear, while the mean lost-step fraction rises from 26.54% to 26.93%. These are repeated measurements on a small scene set and one training seed.

On Lightwell the moving outline retains .333 fine / .674 medium transfer with Shear and .334 / .675 with Ochre. The median cost of Shear rises by about .8 ms at native 1080p on the RTX 3090. The simpler Glint model already achieves .069 random RMS on the same 512 ring test. Motion transforms are a small improvement in some stability measures. They do not account for the difference between our reconstruction and RR.
