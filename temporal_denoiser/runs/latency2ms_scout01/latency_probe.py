"""Untrained 1080p design probes. Run in the RTX project venv at the repository root."""
import io
import warnings

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from temporal_denoiser.model.temporal_filter import frame_scale

H, W = 1080, 1920
NAMES = ("color", "albedo", "normal", "depth", "roughness", "motion_vectors", "history")


def pool(x):
    return F.avg_pool2d(x, 4, 4)


def up(x):
    return F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)


class Probe(nn.Module):
    def __init__(self, hybrid):
        super().__init__()
        self.hybrid = hybrid
        self.coarse = hybrid == 2
        h, w = (H, W) if hybrid == 1 else (H // 4, W // 4)
        self.register_buffer("px", torch.arange(w).float().reshape(1, 1, w) + 0.5)
        self.register_buffer("py", torch.arange(h).float().reshape(1, h, 1) + 0.5)
        self.net = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 21 if self.coarse else (20 if hybrid else 24), 1),
        ).half()

    def empty_state(self, like):
        h, w = like.shape[-2:]
        sizes = (9, h, w) if self.hybrid else (8, h // 4, w // 4)
        if self.coarse:
            sizes = (10, h // 4, w // 4)
        return like.new_zeros((like.shape[0], *sizes))

    def reproj(self, history, flow, z, normal):
        h, w = history.shape[-2:]
        x = self.px[:, :, :w] + flow[:, 0]
        y = self.py[:, :h, :] + flow[:, 1]
        xy = torch.stack((2 / w * x - 1, 2 / h * y - 1), -1)
        old = F.grid_sample(history, xy, align_corners=False, padding_mode="zeros")
        old_n, old_z = old[:, -4:-1], old[:, -1:]
        valid = ((x >= 0.5) & (x <= w - 0.5) & (y >= 0.5) & (y <= h - 0.5)).unsqueeze(1)
        trust = valid * torch.exp(-8 * (z - old_z).abs() - 3 * (normal - old_n).square().sum(1, True))
        return old, trust

    def forward(self, color, albedo, normal, depth, roughness, motion_vectors, history):
        scale = frame_scale(color).clamp_min(1e-8)
        rgb_low = pool(color)
        alb_low, n_low = pool(albedo), pool(normal)
        z = torch.log1p(depth.clamp(0, 10000))
        z_low = pool(z)
        base = [torch.log1p(rgb_low / scale), alb_low, n_low, z_low * 0.1, pool(roughness)]
        if self.coarse:
            flow_low = motion_vectors[:, :, 2::4, 2::4] * 0.25
            old, trust = self.reproj(history, flow_low, z_low, n_low)
            slow, fast, age, deviation = old[:, :3], old[:, 3:4], old[:, 4:5], old[:, 5:6]
            def lum(x):
                return x[:, :1] * 0.2126 + x[:, 1:2] * 0.7152 + x[:, 2:3] * 0.0722
            y = lum(rgb_low)
            keep = trust * (age / (1 + age)).clamp(0, 0.92)
            fast = torch.lerp(y, fast, keep.clamp_max(0.5))
            # Compare the responsive signal to the long history in units of local variation.
            error = (fast - lum(slow)).abs()
            lag = error / (0.10 * scale + deviation + 0.02 * y)
            slow = torch.lerp(rgb_low, slow, keep / (1 + lag))
            deviation = torch.lerp((y - fast).abs(), deviation, keep)
            base += [torch.log1p(slow / scale), torch.log1p(fast / scale), torch.log1p(deviation / scale)]
        elif self.hybrid:
            # One warp reads slow RGB, responsive luminance, effective age and prior geometry.
            old, trust = self.reproj(history, motion_vectors, z, normal)
            slow, fast, age = old[:, :3], old[:, 3:4], old[:, 4:5]
            keep = trust * (age / (1 + age)).clamp(0, 0.92)
            slow = torch.lerp(color, slow, keep)
            lum = color[:, :1] * 0.2126 + color[:, 1:2] * 0.7152 + color[:, 2:3] * 0.0722
            fast = torch.lerp(lum, fast, keep.clamp_max(0.5))
            log_lum = torch.log1p(lum / scale)
            spread = (pool(log_lum.square()) - pool(log_lum).square()).clamp_min(0)
            base += [torch.log1p(pool(slow) / scale), torch.log1p(pool(fast) / scale), spread]
        else:
            # An eight-plane tile state stores four learned features plus geometry.
            flow_low = motion_vectors[:, :, 2::4, 2::4] * 0.25
            old, trust = self.reproj(history, flow_low, z_low, n_low)
            base += [old[:, :4] * trust, trust]
        head = self.net(torch.cat(base, 1).to(self.net[0].weight.dtype)).float()
        # The decoder emits one blend weight per native pixel in the 4x4 footprint.
        retained = F.pixel_shuffle(head[:, :16], 4).sigmoid()
        spatial = up(F.softplus(head[:, 16:19]) * scale)
        material = up(head[:, 19:20].sigmoid())
        spatial = spatial * (1 + material * ((albedo + 0.20) / (up(alb_low) + 0.20) - 1))
        if self.coarse:
            trust_history = up(head[:, 20:].sigmoid())
            estimate = torch.lerp(spatial, up(slow), trust_history)
            out = torch.lerp(estimate, color, retained)
            state = torch.cat((slow, fast, (1 + age * trust).clamp_max(12), deviation, n_low, z_low), 1)
        elif self.hybrid:
            out = torch.lerp(spatial, slow, retained)
            state = torch.cat((slow, fast, (1 + age * trust).clamp_max(12), normal, z), 1)
        else:
            out = torch.lerp(spatial, color, retained)
            state = torch.cat((head[:, 20:].tanh(), n_low, z_low), 1)
        return out.clamp_min(0), state


def compile_engine(model, example):
    import tensorrt as trt
    blob = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, example, blob, input_names=list(NAMES),
                          output_names=["rgb", "next_history"], opset_version=18, dynamo=False)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(blob.getvalue()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(net, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    ctx = engine.create_execution_context()

    def run(*args):
        packed = tuple(x.contiguous() for x in args)
        out = packed[0].new_empty((1, 3, H, W))
        state = torch.empty_like(packed[-1])
        for name, value in zip((*NAMES, "rgb", "next_history"), (*packed, out, state)):
            if not ctx.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(name)
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return out, state

    return run, (logger, runtime, engine, ctx)


@torch.inference_mode()
def main():
    torch.manual_seed(2026)
    with np.load("results/cache/fp16_speed01/native_chromatic_lightwell.npz") as f:
        inputs = []
        for name in NAMES[:-1]:
            x = torch.from_numpy(f[name]).cuda().float()
            if x.ndim == 3:
                x = x.unsqueeze(-1)
            inputs.append(x.permute(0, 3, 1, 2))
    seq = list(zip(*(x.split(1) for x in inputs)))
    models = [Probe(k).cuda().eval() for k in (0, 1, 2)]
    experiments = {}
    keepalive = []
    from pathlib import Path
    run = Path(__file__).parent
    for label, m in zip(("learned", "hybrid-native", "hybrid-tile"), models):
        checkpoint = run / (label + ".pt")
        if checkpoint.is_file():
            m.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        blank = m.empty_state(seq[0][0])
        experiments[label + " eager"] = (m, blank)
        try:
            fn, objects = compile_engine(m, (*seq[0], blank))
        except (RuntimeError, ImportError) as exc:
            print("optional engine", label, str(exc), flush=True)
            continue
        keepalive.append(objects)
        native = blank
        compiled = blank
        errors = []
        for frame in seq:
            a, native = m(*frame, native)
            b, compiled = fn(*frame, compiled)
            assert torch.isfinite(b).all() and torch.isfinite(compiled).all()
            errors.append((a.log1p() - b.log1p()).abs().mean().item())
        print(label, "engine/eager max per-frame mean log RGB difference", max(errors), flush=True)
        experiments[label + " TensorRT"] = (fn, blank)
    times = {key: [] for key in experiments}
    for sweep in range(10):
        order = list(experiments)
        if sweep % 2:
            order.reverse()
        for key in order:
            fn, state = experiments[key]
            ev = [torch.cuda.Event(enable_timing=True) for i in range(len(seq) + 1)]
            ev[0].record()
            for i, frame in enumerate(seq):
                out, state = fn(*frame, state)
                ev[i + 1].record()
            ev[-1].synchronize()
            if sweep >= 2:
                times[key].extend(a.elapsed_time(b) for a, b in zip(ev, ev[1:]))
    for key, row in times.items():
        print(key, "n", len(row), "p50/p95/max ms", np.round(np.percentile(row, [50, 95, 100]), 3), flush=True)


if __name__ == "__main__":
    main()
