# Temporal denoiser release weights

The author's original weights and exports are available under the [MIT License](../../LICENSE), including commercial use. For DaND and DaND-fast, also include the Stage 4 MIT notice and Intel's Apache-2.0 license. See [model redistribution and third-party rights](../../THIRD_PARTY_NOTICES.md#redistributing-models).

**Training provenance.** These weights predate the [dataset cleanup](../../docs/05_asset_cleanup.md). Filtering training archives does not change existing parameters or the training data used by the frozen initializers.

## Rill

The [six published networks](rill/selection.json) and [two parent initializers](rill/initializers/selection.json) include configuration and tensor weights. The manifests give parameter counts, validation selections and SHA-256. Run `python -m rill.corpus --weights` from the repository root to verify the files and run two recurrent frames per network on CPU. [Using Rill](../../rill/README.md#run-a-model) · [Results and training replay](../../rill/release.md)

## DaND

Both PyTorch checkpoints contain the 4,299,902-parameter hybrid model. Use the fine-tuned checkpoint for inference. The base checkpoint reproduces the frozen first-stage comparison.

| Checkpoint | Selected update | SHA-256 |
|---|---:|---|
| [Frozen base](temporal_base.ckpt) | 2,750 in the first joint run | `ee8aa2c6d485d27e490d8f138685e2387f458281e149372536e4dd8bebba9c85` |
| [DaND](temporal_finetuned.ckpt) | 2,800 in the full-model fine-tune | `94f60a6e466ebb29940c207a32313c75d106491cdc778b6164f4f63100adc6ce` |

The video comparison uses the [FP16 pack of DaND](../../temporal_denoiser/runs/precision01/fp16.pt). DaND-fast uses the [fast02 FP16 checkpoint](../../temporal_denoiser/runs/fast02/fp16.pt).

The spatial branch adapts Intel Open Image Denoise's large clean-guide HDR model (Copyright Intel Corporation) under Apache-2.0. The project's model additions use the MIT license. [Apache-2.0 license](../../temporal_denoiser/model/licenses/OIDN-Apache-2.0.txt) · [MIT license](../../temporal_denoiser/model/LICENSE) · [Training and inference](../../temporal_denoiser/)
