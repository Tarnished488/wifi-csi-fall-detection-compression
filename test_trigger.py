import numpy as np

import falldar_feasibility as f


def test_refine_uses_high_rate_only_inside_band():
    pb = np.array([0.45, 0.9, 0.55, 0.1])
    ph = np.array([0.8, 0.2, 0.3, 0.9])
    pred, trig = f.refine(pb, ph, 0.1)
    assert trig.tolist() == [True, False, True, False]
    assert pred.tolist() == [1, 1, 0, 0]


def test_pick_delta_returns_smallest_band_reaching_target():
    y = np.array([1, 1, 0, 0])
    ph = np.array([0.8, 0.2, 0.3, 0.9])
    assert f.pick_delta(y, np.array([0.42, 0.9, 0.55, 0.1]), ph, 1.0) == 0.1
    assert f.pick_delta(y, np.array([0.25, 0.9, 0.1, 0.1]), ph, 1.0) == 0.3
    # unreachable target falls back to the widest band
    assert f.pick_delta(y, np.array([0.0, 0.9, 0.1, 0.1]), np.zeros(4), 1.0) == f.DELTAS[-1]
