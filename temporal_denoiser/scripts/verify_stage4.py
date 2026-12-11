"""Regression checks for reprojection, sample mixing, Cycles packing and HDR scaling."""

import numpy as np
import torch

from temporal_denoiser.data.cycles import cycles_frame
from temporal_denoiser.data.training_clips import averaged_samples, crop_clip
from temporal_denoiser.model.inference_decoder import FoldedUpsampleBlock
from temporal_denoiser.model.spatial_prior import conv_pair
from temporal_denoiser.model.temporal_filter import (
    TemporalFilter,
    model_from_checkpoint,
    reprojection,
    warp,
)


def check_clips():
    n, h, w = 3, 10, 10
    y, x = np.indices((h, w))
    # A translated, non-symmetric pattern makes incorrect signs and XY swaps observable.
    pat = np.stack([np.roll(13 * y + x, (t, 2 * t), (0, 1)) for t in range(n)]).astype(
        "f4"
    )
    rgb = np.repeat(pat[..., None], 3, axis=-1)
    seq = dict(
        reference=rgb,
        color_4spp_qmc=rgb,
        albedo=np.ones_like(rgb),
        normal=np.zeros_like(rgb),
        depth=pat,
        roughness=np.ones_like(pat),
        disocclusion=np.zeros_like(pat),
        motion_vectors=np.broadcast_to([-2.0, -1.0], (n, h, w, 2)),
        samples_8spp=np.broadcast_to(rgb[:, None], (n, 8, h, w, 3)),
    )
    for seed in range(24):
        clip = torch.from_numpy(
            crop_clip(seq, n, h, np.random.default_rng(seed), spp=1)
        )
        torch.testing.assert_close(clip[:, :3], clip[:, 13:16])
        grid, valid = reprojection(clip[1:, 11:13])
        diff = (clip[1:, :3] - warp(clip[:-1, :3], grid)).abs()
        assert (diff * valid).max() < 0.001

    # Distinct powers of two identify the underlying subset at each pixel.
    samples = np.zeros((2, 8, 10, 9, 3), dtype="f4")
    for s in range(8):
        samples[:, s] = 2**s * np.array([1, 2, 4], dtype="f4")
    for spp in (1, 2, 3, 4, 6, 8):
        avg = averaged_samples(samples, spp, np.random.default_rng(42), True)
        bits = np.rint(avg[..., 0] * spp).astype(int)
        assert all(int(b).bit_count() == spp for b in bits.ravel())
        np.testing.assert_array_equal(avg[..., 1], 2 * avg[..., 0])


def check_cycles():
    rgb = np.ones((3, 4, 3), "f4")
    rgb[0] *= 2
    v = np.broadcast_to([3, -2, 50, 60], (3, 4, 4))
    normal = np.broadcast_to([0, 0, -1], (3, 4, 3))
    packed = cycles_frame(
        rgb, rgb, normal, rgb[..., 0], rgb[..., 0], v, np.eye(4), bottom_up=True
    )
    assert packed.shape == (13, 3, 4)
    np.testing.assert_array_equal(packed[0, -1], 2)
    np.testing.assert_array_equal(packed[8], 1)
    np.testing.assert_array_equal(packed[11], 3)
    np.testing.assert_array_equal(packed[12], 2)


def check_folded_upsampling():
    # A one-pixel input isolates the four output phases at the zero-padded edge.
    # An odd rectangle also exercises the kernel orientation in the interior.
    torch.manual_seed(173)
    with torch.inference_mode():
        stage = conv_pair(12, 9)
        folded = FoldedUpsampleBlock(stage, low_channels=7)
        for h, w in ((1, 1), (7, 9)):
            low = torch.randn(1, 7, h, w)
            skip = torch.randn(1, 5, 2 * h, 2 * w)
            expanded = torch.nn.functional.interpolate(
                low, scale_factor=2, mode="nearest"
            )
            expected = stage(torch.cat((expanded, skip), dim=1))
            torch.testing.assert_close(
                folded(low, skip), expected, atol=1e-6, rtol=1e-5
            )


def check_model(device="cpu", weights=None):
    torch.manual_seed(37)
    model = (
        (
            model_from_checkpoint(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
            if weights
            else TemporalFilter()
        )
        .to(device)
        .eval()
    )
    x = torch.rand(1, 13, 29, 47, device=device)
    x[:, 11:] = x[:, 11:] * 4 - 2
    s0 = model.initial_state(x)
    scaled_state = s0
    with torch.inference_mode():
        for _ in range(4):
            x[:, :3] = torch.rand_like(x[:, :3]) * 8
            y, s0 = model(x, s0)
            brighter = x.clone()
            brighter[:, :3] *= 11
            y2, scaled_state = model(brighter, scaled_state)
            torch.testing.assert_close(y * 11, y2, rtol=2e-4, atol=1e-5)
        x[:, :3] = 0
        y, _ = model(x, model.initial_state(x))
        assert torch.isfinite(y).all() and (y == 0).all()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights")
    args = parser.parse_args()
    check_clips()
    check_cycles()
    check_folded_upsampling()
    check_model(args.device, args.weights)
    print(f"Stage 4 checks passed ({args.device})")
