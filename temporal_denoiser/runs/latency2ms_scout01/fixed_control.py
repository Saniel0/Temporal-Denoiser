"""Time the analytical quarter-resolution history used by the trained hybrid."""
from pathlib import Path
import numpy as np
import torch

from latency_probe import Probe, NAMES, pool, up
from temporal_denoiser.model.temporal_filter import frame_scale


class FixedControl(Probe):
    def __init__(self):
        super().__init__(2)
        del self.net

    def forward(self, color, albedo, normal, depth, roughness, flow, history):
        scale = frame_scale(color).clamp_min(1e-8)
        rgb = pool(color)
        n = pool(normal)
        z = pool(torch.log1p(depth.clamp(0, 10000)))
        old, trust = self.reproj(history, flow[:, :, 2::4, 2::4] * 0.25, z, n)
        slow, fast, age, deviation = old[:, :3], old[:, 3:4], old[:, 4:5], old[:, 5:6]
        def lum(x):
            return x[:, :1] * 0.2126 + x[:, 1:2] * 0.7152 + x[:, 2:3] * 0.0722
        y = lum(rgb)
        keep = trust * (age / (1 + age)).clamp(0, 0.92)
        fast = torch.lerp(y, fast, keep.clamp_max(0.5))
        lag = (fast - lum(slow)).abs() / (0.10 * scale + deviation + 0.02 * y)
        slow = torch.lerp(rgb, slow, keep / (1 + lag))
        deviation = torch.lerp((y - fast).abs(), deviation, keep)
        state = torch.cat((slow, fast, (1 + age * trust).clamp_max(12), deviation, n, z), 1)
        return up(slow), state


@torch.inference_mode()
def main():
    m = FixedControl().cuda().eval()
    hybrid = Probe(2).cuda().eval()
    hybrid.load_state_dict(torch.load(Path(__file__).with_name("hybrid-tile.pt"), map_location="cpu", weights_only=True))
    with np.load("results/cache/fp16_speed01/native_chromatic_lightwell.npz") as f:
        inputs = []
        for name in NAMES[:-1]:
            x = torch.from_numpy(f[name]).cuda().float()
            if x.ndim == 3:
                x = x.unsqueeze(-1)
            inputs.append(x.permute(0,3,1,2))
    seq = list(zip(*(x.split(1) for x in inputs)))
    a = m.empty_state(seq[0][0])
    b = a
    for frame in seq:
        pred, a = m(*frame, a)
        _, b = hybrid(*frame, b)
        torch.testing.assert_close(pred, up(b[:, :3]), rtol=0, atol=0)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    times = []
    for sweep in range(10):
        state = m.empty_state(seq[0][0])
        events = [torch.cuda.Event(enable_timing=True) for i in range(len(seq)+1)]
        events[0].record()
        for i, frame in enumerate(seq):
            pred, state = m(*frame, state)
            events[i+1].record()
        events[-1].synchronize()
        if sweep >= 2:
            times.extend(a.elapsed_time(b) for a,b in zip(events,events[1:]))
    print("Fixed only (eager); exact analytical state check passed; p50/p95/max ms:", np.round(np.percentile(times,[50,95,100]),3), flush=True)


if __name__ == "__main__":
    main()
