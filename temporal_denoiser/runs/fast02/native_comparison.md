# Native 1080p comparisons on the RTX 3090

The FP16 release is on the left and fast02 is on the right. Each image occupies 1920 × 1080 pixels within a 3840 × 1128 video. Labels occupy 48 rows above the two panels. Both models receive the same input frame and use independent recurrent histories, starting empty. Each five-second video runs at 24 fps. Each scene uses one reference-derived exposure across both models, both sample budgets and all 120 frames. The camera preserves the square scene’s vertical field of view and adds the widescreen area on the sides.

| Scene | 1 spp | 4 spp | Exposure multiplier |
|---|---|---|---:|
| 15 · Kinetic Mirror Gallery | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/15_kinetic_mirror_gallery_1spp_fullframe_1080p_fp16_vs_fast02.mp4) · [lossless RGB](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/15_kinetic_mirror_gallery_1spp_fullframe_1080p_fp16_vs_fast02.mkv) | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/15_kinetic_mirror_gallery_4spp_fullframe_1080p_fp16_vs_fast02.mp4) · [lossless RGB](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/15_kinetic_mirror_gallery_4spp_fullframe_1080p_fp16_vs_fast02.mkv) | 1.852417 |
| 16 · Chromatic Lightwell | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/16_chromatic_lightwell_1spp_fullframe_1080p_fp16_vs_fast02.mp4) · [lossless RGB](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/16_chromatic_lightwell_1spp_fullframe_1080p_fp16_vs_fast02.mkv) | [MP4](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/16_chromatic_lightwell_4spp_fullframe_1080p_fp16_vs_fast02.mp4) · [lossless RGB](sftp://saniel@192.168.1.229/home/saniel/Temporal-Denoiser/results/videos/fast02/16_chromatic_lightwell_4spp_fullframe_1080p_fp16_vs_fast02.mkv) | 2.540830 |

The 1-spp inputs use genuine single-path renders and share the 4-spp guide frames. Separate rendering can produce different random realizations at the same camera pose. The two panels within each video always use identical noisy RGB. ACES tonemapping and the sRGB transfer are shared. FFV1 decoding reproduced the source RGB byte-for-byte for all four masters. The H.264 playback copies use BT.709 matrix coefficients and sRGB transfer metadata. Their per-channel mean absolute decode errors were below 1.5 levels on the 0–255 scale for each sequence. [Render and verification code](../fp16_speed01/compare_videos.py)

## GPU inference times

Entries are median / 95th-percentile milliseconds per frame, with 72 steady-state measurements per cell. All methods processed the same native-resolution timing clips with GPU-resident inputs. Results describe the repository’s implementations on the [RTX 3090 benchmark system](../../../README.md#benchmark-system) with a 250 W power limit and the Tensor Core FP32 accumulation unlock enabled.

| Scene | SPP | fast02 TensorRT FP16 | Native DLSS RR | NPPD-Small PyTorch FP32 | NPPD-Small PyTorch mixed FP16 |
|---|---:|---:|---:|---:|---:|
| 15 · Kinetic Mirror Gallery | 1 | 7.45 / 7.61 | 9.32 / 9.69 | 179.74 / 188.97 | 128.87 / 137.26 |
| 15 · Kinetic Mirror Gallery | 4 | 7.57 / 7.68 | 9.56 / 9.71 | 206.32 / 210.64 | 148.87 / 151.07 |
| 16 · Chromatic Lightwell | 1 | 7.62 / 7.73 | 9.74 / 9.79 | 186.89 / 190.16 | 131.79 / 138.98 |
| 16 · Chromatic Lightwell | 4 | 7.65 / 7.75 | 9.74 / 9.89 | 209.35 / 213.04 | 149.69 / 152.74 |

Each test window covers 16 consecutive frames, starting at frame 0 or 60. The benchmark warms each implementation for one full window and then replays it three times with independently reset history. It records all frames and omits the first four per pass from the table. CUDA events on the evaluation stream enclose the model and its recurrent update. Rendering, input uploads, guide preparation, initialization and output readback occur outside timing. fast02 includes its runner’s GPU layout conversion. The per-frame file includes reset and warm-up frames from the three measured passes. [Frame timings](native_baselines.csv) · [Benchmark](native_baselines.py) · [Ray and guide preparation](native_baseline_inputs.py)

NPPD-Small uses the repository’s PyTorch implementation with the authors’ small_2_spp checkpoint for 1 spp and small_4_spp for 4 spp. Four-sample inference receives four independent ray colors, and its per-pixel guides are repeated across samples. NPPD internally pads 1080 rows to 1088. The mixed-precision column enables PyTorch FP16 autocast on that same network and measures runtime only. DLSS RR uses the native NVIDIA NGX CUDA backend with 1920 × 1080 input and output, DLAA mode, linear depth, HDR and automatic exposure. The project’s archive adapter derives specular albedo from roughness, normals and view direction. Both DLSS RR and fast02 receive the averaged RGB of the same rays. [NPPD adapter](../../../src/baselines/nppd_wrapper.py) · [NGX backend](../../../src/baselines/dlss_rr_native.cpp)

A three-frame regression check compared the timing changes with the original adapters. Both NPPD checkpoints and the NGX reconstruction returned bit-identical RGB outputs. To reproduce the GPU timing after preparing the two native frame packs, run the following from the server repository root. The input directory also holds the timing-only ray and first-hit arrays.

```sh
.venv/bin/python scripts/build_dlss_rr.py
PYTHONPATH=. .venv/bin/python -m temporal_denoiser.runs.fast02.native_baseline_inputs \
  "$input_dir" 13_kinetic_mirror_gallery 14_chromatic_lightwell
PYTHONPATH=src/baselines:results/cache/fp16_speed01/runtime:. .venv/bin/python \
  -m temporal_denoiser.runs.fast02.native_baselines "$input_dir" --output "$new_csv"
```

fast02 has 3,857,777 learned parameters, counted from the selected PyTorch model. The release has 4,299,902. The fast model lineage began with all 3,848,387 spatial-prior parameters copied from the frozen FP16 release, equivalent to 99.76% of fast02’s final parameter count. fast02 inherited the quarter-resolution student’s step-528 weights and introduced 102 additional parameters. The spatial branch was fine-tuned. The earlier 7.84 ms result was the optimized TensorRT deployment. Eager PyTorch measured 17.11 ms median on that earlier native scene 16 clip. [Student results](README.md)
