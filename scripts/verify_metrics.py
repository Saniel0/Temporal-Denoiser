"""Unit tests verifying spatial & temporal metrics behavior."""
from __future__ import annotations

import numpy as np

from src.metrics.evaluator import SequenceEvaluator


def main():
    rng = np.random.default_rng(123)
    T, H, W = 12, 128, 128

    # Smooth moving gradient pattern (camera panning 2 px/frame right -> mv_x = -2)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    ref = np.zeros((T, H, W, 3), dtype=np.float32)
    mv = np.zeros((T, H, W, 2), dtype=np.float32)
    disocc = np.zeros((T, H, W), dtype=bool)
    for t in range(T):
        x_shift = xx + 2.0 * t
        ref[t, ..., 0] = 0.4 + 0.35 * np.sin(0.08 * x_shift) * np.cos(0.06 * yy)
        ref[t, ..., 1] = 0.4 + 0.35 * np.cos(0.07 * x_shift + 0.5)
        ref[t, ..., 2] = 0.35 + 0.25 * np.sin(0.05 * yy)
        if t > 0:
            mv[t, ..., 0] = -2.0
            disocc[t, :, -3:] = True

    ev = SequenceEvaluator(fvvdp_device="cpu")

    # 1. Reference vs Reference must be exact zero error and JOD=10
    m_ref = ev.evaluate(ref, ref, mv, disocc, exposure=1.0)
    print("Ref vs Ref:", m_ref)
    assert m_ref["RelMSE"] < 1e-8
    assert m_ref["tGrad"] < 1e-8
    assert m_ref["tWarp_gt"] < 1e-4
    assert m_ref["tFlicker"] < 1e-8
    assert m_ref["HDR-FLIP"] < 1e-5
    assert m_ref["FovVideoVDP"] > 9.99

    # 2. Temporal flicker (alternating +/- noise per frame) must degrade tFlicker & FovVideoVDP
    flicker = ref.copy()
    for t in range(T):
        sign = 1.0 if t % 2 == 0 else -1.0
        flicker[t] = np.clip(flicker[t] + sign * 0.08, 0.0, 2.0)
    m_flicker = ev.evaluate(flicker, ref, mv, disocc, exposure=1.0)
    print("Flicker:", m_flicker)
    assert m_flicker["tFlicker"] > 0.05
    assert m_flicker["FovVideoVDP"] < m_ref["FovVideoVDP"] - 1.0

    # 3. Temporal lag (exponential smoothing toward frame 0 without motion compensation) must degrade tWarp_gt & tGrad
    lagged = np.empty_like(ref)
    lagged[0] = ref[0]
    for t in range(1, T):
        lagged[t] = 0.75 * lagged[t - 1] + 0.25 * ref[t]
    m_lag = ev.evaluate(lagged, ref, mv, disocc, exposure=1.0)
    print("Lagged:", m_lag)
    assert m_lag["tWarp_gt"] > 0.004
    assert m_lag["tGrad"] > 0.004

    print("PASS: All metric sanity checks passed!")


if __name__ == "__main__":
    main()
