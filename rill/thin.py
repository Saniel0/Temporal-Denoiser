"""Width reduction for the native outer path or the all-native CNN."""

import torch
from torch import nn


def select(width, *sources):
    # Both sides of a residual addition must agree on which channels to retain.
    strength = sum(m.weight.detach().float().square().sum((1, 2, 3)) for m in sources)
    return strength.topk(width).indices.sort().values


@torch.no_grad()
def reduce_conv(m, inputs=None, outputs=None):
    weight = m.weight
    bias = m.bias
    if inputs is not None:
        weight = weight.index_select(1, inputs)
    if outputs is not None:
        weight = weight.index_select(0, outputs)
        bias = bias.index_select(0, outputs)
    out = nn.Conv2d(
        weight.shape[1], weight.shape[0], m.kernel_size, m.stride, m.padding, m.dilation
    ).to(weight)
    out.weight.copy_(weight)
    out.bias.copy_(bias)
    return out


@torch.no_grad()
def compress(net, mode):
    if (
        mode not in ("outer", "flat")
        or net.dye is None
        or net.light is None
        or net.extra is not None
        or net.correspondence is not None
        or net.config.get("thin")
        or not net.config.get("native_outer" if mode == "outer" else "full_grid")
    ):
        raise ValueError(
            "Use the matching native backbone with dye and lighting enabled"
        )
    a, b, c = net.halfway, net.core, net.wide
    start = select(16, a[0][0])
    skip = select(16, a[1][0], net.middle[0])
    end = select(16, net.decode[0][0])
    a[0][0] = reduce_conv(a[0][0], outputs=start)
    a[1][0] = reduce_conv(a[1][0], start, skip)
    if mode == "flat":
        i = select(16, b[0][0])
        j = select(16, b[1][0])
        mid = select(16, b[2][0], net.light, c[2][0])
        u = select(16, c[0][0])
        v = select(16, c[1][0])
        b[0][0] = reduce_conv(b[0][0], skip, i)
        b[1][0] = reduce_conv(b[1][0], i, j)
        b[2][0] = reduce_conv(b[2][0], j, mid)
        net.light = reduce_conv(net.light, outputs=mid)
        c[0][0] = reduce_conv(c[0][0], mid, u)
        c[1][0] = reduce_conv(c[1][0], u, v)
        c[2][0] = reduce_conv(c[2][0], v, mid)
    else:
        mid = None
        b[0][0] = reduce_conv(b[0][0], skip)
    net.middle[0] = reduce_conv(net.middle[0], mid, skip)
    net.decode[0][0] = reduce_conv(net.decode[0][0], skip, end)
    net.decode[-1] = reduce_conv(net.decode[-1], end)
    net.dye = reduce_conv(net.dye, skip)
    net.config["thin"] = mode
