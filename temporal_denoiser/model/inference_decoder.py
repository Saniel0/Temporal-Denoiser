"""Inference-only algebraic folding of the spatial prior's nearest-neighbor decoder."""

import torch
import torch.nn.functional as F
from torch import nn

from .spatial_prior import decode_pu, encode_pu


class FoldedUpsampleBlock(nn.Module):
    def __init__(self, stage, low_channels):
        super().__init__()
        conv, activation, self.refine, self.finish = stage
        self.activation = activation
        # The first conv sums two branches. Nearest upsampling is zero insertion
        # followed by a 2x2 box. Compose the box with the flipped 3x3 low branch
        # in FP32 before rounding for inference. Padding 1 reproduces the edges.
        weight = conv.weight.detach().float()
        low = weight[:, :low_channels].transpose(0, 1).flip((-2, -1))
        kernel = F.conv_transpose2d(
            low.reshape(-1, 1, 3, 3), weight.new_ones(1, 1, 2, 2)
        )
        self.register_buffer(
            "upsample", kernel.reshape(low_channels, conv.out_channels, 4, 4)
        )
        self.register_buffer("skip", weight[:, low_channels:].contiguous())
        self.register_buffer("bias", conv.bias.detach())

    def forward(self, low, skip):
        expanded = F.conv_transpose2d(low, self.upsample, stride=2, padding=1)
        detail = F.conv2d(skip, self.skip, self.bias, padding=1)
        return self.finish(self.refine(self.activation(expanded + detail)))


class InferenceSpatialPrior(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.encoder = prior.encoder
        self.rgb = prior.rgb
        self.decoder = nn.ModuleList()
        low_channels = self.encoder[-1][2].out_channels
        for stage in prior.decoder:
            self.decoder.append(FoldedUpsampleBlock(stage, low_channels))
            low_channels = stage[2].out_channels

    def forward(self, rgb, albedo, normal, scale):
        h, w = rgb.shape[-2:]
        exposure = 0.18 / scale
        guides = torch.cat((encode_pu(rgb * exposure), albedo, 0.5 * normal + 0.5), 1)
        x = F.pad(guides, (0, (-w) % 16, 0, (-h) % 16), mode="replicate")
        x = x.to(dtype=self.rgb.weight.dtype, memory_format=torch.channels_last)
        skips = []
        for stage in self.encoder[:-1]:
            skips.append(x)
            x = F.max_pool2d(stage(x), 2)
        x = self.encoder[-1](x)
        for layer, skip in zip(self.decoder, reversed(skips)):
            x = layer(x, skip)
        return decode_pu(self.rgb(x)[..., :h, :w]) / exposure
