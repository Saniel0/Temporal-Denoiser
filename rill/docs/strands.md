# Why do the strands look different?

[Same-frame comparison](../compare.html#study16/surf/atrium) · [Ablation table](../results/fibers/ablation.csv) · [Measurement](../studies/strands.py) · [Architecture history](overnight.md#surf)

**Surf** is the first CNN in this family with a native five-channel FP32 history. One bilinear warp brings forward the previous denoised HDR RGB, log depth and coverage. A 16-channel full-size branch and a half, quarter and eighth scale context branch predict color, history retention and direct sample use. It took 6.26–6.32 ms median in the 3090 pilot. It is still useful as a reference for quiet strands despite desaturation. Recall and its descendants keep full-size RGB and add a learned scalar to the recurrent state. They change analysis, synthesis, losses and training data as well. A comparison between checkpoints alone cannot distinguish the effects of those changes.

## Separate thin geometry from light

The old Medusae mask groups non-emitting filaments and emitting lace because both have roughness .43. The new probe checks the two distinct filament albedos against the lace albedo and fails on unknown colors. It excludes a three-pixel band around other body parts and lace for the filament measurement. The adjacent gap consists of non-hair pixels within one pixel of hair, with the same exclusion. These masks use held-out guides for evaluation only.

Two independent 1-spp paths run from frame 0 through 85. Frames 73–85 at 512 × 512 contain 107,076 isolated hair samples, 39,446 lace samples and 246,703 gap samples across time. Work in mean RGB after log(1 + RGB / scale) with a shared exposure. **Fine** projects output detail relative to a 5 × 5 mean onto reference detail. **Separation** is the difference of the mean strand and gap divided by the reference difference (.37835). Both target 1. Excess can indicate overbright lines or dark gaps. **Noise** estimates sensitivity to the ray draw as the RMS difference divided by √2. It does not measure motion shared between draws. Vendor rows use only the primary draw, so noise is left blank.

| Model | Hair fine | Separation | Hair noise ↓ | Lace fine | Bell fine |
|---|---:|---:|---:|---:|---:|
| DLSS RR | .817 | 1.305 | | .561 | .390 |
| NRD ReLAX | .787 | 1.324 | | .801 | .247 |
| Surf | .400 | .754 | .036 | .197 | .102 |
| Compact | .684 | 1.224 | .094 | .303 | .105 |
| Swift | .931 | 1.762 | .080 | .300 | .105 |
| Recall | .944 | 1.734 | .087 | .337 | .124 |
| Veil | .943 | 1.616 | .090 | .358 | .141 |
| Ochre | .623 | 1.131 | .089 | .242 | .116 |
| Fresco | .495 | .922 | .130 | .371 | .157 |
| Atrium | .341 | .721 | .157 | .456 | .197 |
| Sieve | .634 | 1.196 | .082 | .361 | .164 |
| Linen | .934 | 1.797 | .088 | .370 | .142 |

Surf darkens the strands by .214 and their immediate surroundings by .121. Its quiet presentation is real, but its hair fine score is low. Recall puts the strands .309 above the reference and the gaps .032 above it. Relative to the region three to five pixels away, its immediate gap has .051 more positive bias. This is consistent with the earlier observation of bloom. Atrium has the opposite problem on these filaments. It loses separation while recovering more interior and lace detail. Treating every soft strand as glow would target the wrong problem.

## Change one path at a time

| Model | Fine normally | Clear state every frame | Bypass display gain | Noise normally → cleared |
|---|---:|---:|---:|---:|
| Surf | .400 | .449 | | .036 → .068 |
| Recall | .944 | .877 | | .087 → .113 |
| Ochre | .623 | .704 | .662 | .089 → .107 |
| Fresco | .495 | .552 | .641 | .130 → .134 |
| Atrium | .341 | .422 | .448 | .157 → .192 |
| Sieve | .634 | .714 | .701 | .082 → .108 |
| Linen | .934 | .854 | .810 | .088 → .129 |

1. Surf's mean history gate on strands was .635 against .351 for Atrium. Clearing history almost doubles Surf's noise and increases Atrium's by 22%. The effective direct input coefficient at full coverage is below .006 for both. The nonlinear estimate can still use noisy current-frame information. The gate alone cannot explain the difference.
2. Ochre and later models have a learned display gain multiplying local log-albedo detail. This is downstream of the stored RGB. Bypassing the gain in Atrium raises separation from .721 to .909 and hair fine from .341 to .448. Hair noise moves from .157 to .153. Fresco also recovers contrast with the gain disabled. The gain helps Linen, so its effect depends on the fitted weights.
3. No single bypass brings Atrium to RR. A promising follow-up is to supervise small bright curves and adjacent dark gaps separately while keeping the clean history. The tests above measure the effect of removing a pathway at inference in an already trained network. They do not predict how a fresh training run would compensate.

```bash
python -m rill.studies.strands "$EV" rill/results/fibers/ablation.csv \
  rill/work/{surf,compact,swift,recall,veil,ochre,fresco,atrium,sieve,linen}.pt
```

## Native-resolution cross-check

[1080p strands](../compare.html#study16/wick/gauze) · [Bell at lower display exposure](../compare.html#dim16/atrium/wick) · [Matched measurements](../results/native_larger/native16.csv)

The shared native capture includes 12 frames at 1 spp from 68 to 79, with an independent 256-spp reference at 79. Fine transfer here uses the cross-power of two reference halves in the denominator. The native archive groups strands and lace. It checks whether the effect generalizes to a larger image, without repeating the separate-material ablations above.

| Model | Thread and lace fine | Thread and lace bias | Bell fine | Bell bias |
|---|---:|---:|---:|---:|
| DLSS RR | .687 | +.095 | .482 | +.097 |
| ReLAX | .727 | −.004 | .387 | +.056 |
| Surf | .284 | −.224 | .159 | −.117 |
| Recall | .484 | +.041 | .195 | +.271 |
| Fresco | .284 | −.214 | .236 | −.001 |
| Atrium | .275 | −.324 | .287 | −.202 |
| Linen | .445 | −.072 | .209 | −.060 |
| Gauze | .440 | −.063 | .199 | −.024 |
| Wick | .501 | −.046 | .280 | −.034 |

Atrium still loses fine strands, and its negative bias is large. With new examples Wick improves transfer relative to Gauze by 14% on strands plus lace and 41% on the bell. Both used the same training recipe. The result supports more training diversity in thin structures. Some lines remain broken, and a single native frame cannot establish stability. The gain comes with regressions on moving rings and glass. The 512 and native measurements have different exposure, history length and masks, so compare models within a table.
