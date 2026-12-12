"""Evaluate fine self-lit curves on three Lantern Alley signs. Test-side metadata only."""

import torch

from rill.studies.regions import dilate


def masks(seq):
    # The enamel tubes are distinct in world Z and share a single finish.
    pos = torch.from_numpy(seq["position"][..., 2])
    albedo = torch.from_numpy(seq["albedo"][..., 1]).float()
    enamel = (albedo - 0.59).abs() < 0.001
    return {
        name: enamel & ((pos - z).abs() < 0.014)
        for name, z in (("near", -0.761), ("middle", 2.839), ("far", 6.039))
    }


def cyan(x):
    return 0.5 * (x[:, 1] + x[:, 2])


def measure(name, clean, draws, regions):
    a, b = draws
    avg = 0.5 * (a + b)
    for sign, mask in regions.items():
        # Restrict computation to a common local box for the complete sequence.
        _, ys, xs = torch.where(mask)
        crop = (
            slice(None),
            slice(max(0, int(ys.min()) - 9), int(ys.max()) + 10),
            slice(max(0, int(xs.min()) - 9), int(xs.max()) + 10),
        )
        core = mask[crop]
        halo = dilate(core, 1) & ~core
        outer = dilate(core, 3) & ~dilate(core, 1)
        for period, lo, hi in (("hold", 16, 40), ("pan", 48, 84)):
            s = slice(lo, hi)

            def value(x, region, s=s, crop=crop):
                return x[crop][s][region[s]].mean()

            def contrast(x, value=value, core=core, outer=outer):
                return value(x, core) - value(x, outer)

            level = contrast(clean)
            if level <= 0:
                raise ValueError(f"No reference stroke at {sign}")
            error = avg[crop] - clean[crop]
            row = {
                "model": name,
                "period": period,
                "sign": sign,
                "pixels": int(core[s].sum()),
                "contrast": float(contrast(avg) / level),
                "core": float(value(avg, core) / value(clean, core)),
                "halo": float(error[s][halo[s]].mean() / level),
                "outer": float(error[s][outer[s]].mean() / level),
                "random": float(
                    ((a[crop][s] - b[crop][s])[core[s]].square().mean() * 0.5).sqrt()
                    / level
                ),
            }
            # Use two-frame vacated and approaching areas in screen coordinates.
            # Subtract the current target to account for illuminated surroundings.
            if period == "pan":
                clean_gap = ~dilate(core, 1)[s]
                behind = clean_gap & core[lo - 2 : hi - 2]
                ahead = clean_gap & core[lo + 2 : hi + 2]
                for label, m in [("behind", behind), ("ahead", ahead)]:
                    row[label + "_n"] = int(m.sum())
                    row[label] = (
                        float(error[s][m].mean() / level) if m.sum() >= 100 else None
                    )
            else:
                row.update(behind_n=0, behind=None, ahead_n=0, ahead=None)
            yield row
