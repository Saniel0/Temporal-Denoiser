"""One matched training pass per design and fixed-window evaluation."""
import json
import math
from pathlib import Path
import numpy as np
import torch

from latency_probe import Probe
from temporal_denoiser.model.temporal_filter import frame_scale
from temporal_denoiser.inference import Stage4Denoiser
from temporal_denoiser.scripts.prepare_paired_clips import ROOT, SPLIT
from temporal_denoiser.scripts.train_full_temporal import metrics, NAMES, predict
from temporal_denoiser.scripts.train_paired_temporal import load_pair

RUN = Path(__file__).parent
SEED = 260311


def student_sequence(model, frames):
    state = model.empty_state(frames[:, 0])
    outputs = []
    for frame in frames.unbind(1):
        output, state = model(*frame.split((3, 3, 3, 1, 1, 2), 1), state)
        outputs.append(output)
    return torch.stack(outputs, dim=1)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    split = json.loads(SPLIT.read_text())
    assert len(split["train"]) == 264 and len(split["validation"]) == 22
    assert not set(split["train"]) & set(split["validation"])
    models = {}
    for name, kind in (("learned", 0), ("hybrid-tile", 2)):
        torch.manual_seed(SEED)
        models[name] = Probe(kind).cuda().float()
    optim = {k: torch.optim.AdamW(m.parameters(), lr=0.002) for k, m in models.items()}
    coefs = torch.tensor([1, 0.3, 0.2, 0.25, 0.35, 0.4, 0.4, 0.4, 0.10, 0.25, 0], device="cuda")
    order = rng.permutation(split["train"])
    for step, seqname in enumerate(order):
        spp = 1 if step % 2 == 0 else 4
        crop = rng.integers(2)
        frames, ref = load_pair(ROOT / "train" / f"{seqname}_{crop}.npz", spp, rng)
        for k,m in models.items():
            optimizer = optim[k]
            optimizer.param_groups[0]["lr"] = 0.0004 + 0.0016 * (1 + math.cos(math.pi * step / len(order))) / 2
            optimizer.zero_grad(set_to_none=True)
            out = student_sequence(m, frames)
            values = metrics(out, frames, ref)
            obj = values @ coefs
            if not torch.isfinite(obj):
                raise ValueError(f"{k} nonfinite at {step}")
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        if (step + 1) % 66 == 0:
            print("trained matched steps", step + 1, flush=True)
    for k,m in models.items():
        torch.save(m.cpu().state_dict(), RUN / (k + ".pt"))
        m.cuda().eval().net.half()
    models["fast02"] = Stage4Denoiser("temporal_denoiser/runs/fast02/fp16.pt", "cuda").model.eval()
    rows = []
    with torch.inference_mode():
        for spp in (1, 4):
            for seqname in split["validation"]:
                frames, ref = load_pair(ROOT / "validation" / f"{seqname}_1.npz", spp)
                for k, m in {**models, "noisy": None}.items():
                    if k == "noisy":
                        out = frames[:, :, :3]
                    elif k == "fast02":
                        out = predict(m, frames, False)
                    else:
                        out = student_sequence(m, frames)
                    v = metrics(out, frames, ref, evaluate=True)
                    unit = frame_scale(ref[:1]).clamp_min(1e-8)
                    logerr = (out / unit).log1p() - (ref / unit).log1p()
                    flicker = logerr.diff(n=2, dim=1).abs().mean()
                    v = torch.cat((v,flicker[None]))
                    assert torch.isfinite(v).all()
                    rows.append(dict(name=k, spp=spp, sequence=seqname, **dict(zip((*NAMES,"normalized_flicker"),v.tolist()))))
    (RUN / "validation.json").write_text(json.dumps(rows, indent=1))
    for spp in (1,4):
        for k in ("noisy", "learned", "hybrid-tile", "fast02"):
            selected = [r for r in rows if r["spp"] == spp and r["name"] == k]
            print(spp, k, {m:round(np.mean([r[m] for r in selected]),5) for m in ("log_rgb","edge","warp","pair_change","normalized_flicker")}, flush=True)


if __name__ == "__main__":
    main()
