"""Use the inherited spatial prior at two samples per five native pixels."""

import torch
import torch.nn.functional as F

from .fast_temporal import FastTemporalFilter


class FractionalPriorFilter(FastTemporalFilter):
    def __init__(self):
        super().__init__(spatial_stride=3, local_detail=True)
        self.spatial_stride = 2.5

    def reduce(self, x):
        b, c, h, w = x.shape
        x = F.pad(x, (0, (-w) % 5, 0, (-h) % 5), mode="replicate")
        # Two equal-area cells split only the middle pixel of each five-pixel
        # group. Compute separably in floating point to retain HDR sample energy.
        tiles = x.reshape(b, c, (h + 4) // 5, 5, (w + 4) // 5, 5)
        mid = 0.2 * tiles[..., 2]
        left = 0.4 * (tiles[..., 0] + tiles[..., 1]) + mid
        right = 0.4 * (tiles[..., 3] + tiles[..., 4]) + mid
        rows = torch.stack((left, right), dim=-1).flatten(-2)
        mid = 0.2 * rows[:, :, :, 2]
        upper = 0.4 * (rows[:, :, :, 0] + rows[:, :, :, 1]) + mid
        lower = 0.4 * (rows[:, :, :, 3] + rows[:, :, :, 4]) + mid
        return torch.stack((upper, lower), dim=3).flatten(2, 3)
