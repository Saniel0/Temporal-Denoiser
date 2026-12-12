"""Renderer and Stage 4 entry points."""

import torch
from torch import nn

from rill.layers import CHANNELS
from rill.model import load
from temporal_denoiser.inference import Stage4Denoiser


class PackedFrame(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def initial_state(self, frame):
        return self.net.empty_state(frame)

    def forward(self, frame, history):
        return self.net(*frame.split(CHANNELS, 1), history)


class RillDenoiser(Stage4Denoiser):
    name = "Rill"

    def __init__(self, weights, device="cpu", *, half=False):
        self.device = torch.device(device)
        self.model = PackedFrame(load(weights, self.device, half)).eval()
