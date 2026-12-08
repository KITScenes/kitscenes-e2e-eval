"""Displacement errors (ADE / FDE) in the convention of the KITScenes paper.

1. Every prediction is resampled to a 5 Hz grid (0.2, 0.4, ... s) by linear interpolation between its
   points; grid times before its first point are linearly extrapolated from its first two points
   (e.g. 0.2 s and 0.4 s for a 2 Hz prediction, whose first point is at 0.5 s).
2. The error at each grid time is the 2-D distance (x, y) to the reference trajectory at that time.
3. ADE@h is the mean error over the grid times up to h, FDE@h the error at h.

A horizon is only scored if the prediction reaches it (no extrapolation beyond the last point), unless
``extrapolate=True``: then the last two points are extended linearly (constant velocity), as in the
paper's supplementary table up to 5 s.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Dict, Optional, Sequence

import numpy as np

from kitscenes_e2e_eval.predictions import Prediction

GRID_HZ = 5.0
REFERENCE_HZ = 10.0
HORIZONS_S = (1, 2, 3, 4, 5)
MAIN_HORIZON_S = 3
_EPS = 1e-9


def resample_linear(t: np.ndarray, y: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """Piecewise-linear resampling of ``y`` (N, D) at times ``t`` (N, ascending, N >= 2) to ``t_new``.

    Outside ``[t[0], t[-1]]`` the first / last segment is extended linearly (same as
    ``scipy.interpolate.interp1d(t, y, axis=0, fill_value="extrapolate")``).
    """
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    t_new = np.asarray(t_new, dtype=np.float64)
    if len(t) < 2:
        raise ValueError("need at least 2 points")
    seg = np.clip(np.searchsorted(t, t_new, side="right") - 1, 0, len(t) - 2)
    t0, t1 = t[seg], t[seg + 1]
    w = ((t_new - t0) / (t1 - t0))[:, None]
    return y[seg] * (1.0 - w) + y[seg + 1] * w


def grid_times(horizon_s: float) -> np.ndarray:
    """The 5 Hz grid up to *horizon_s*: 0.2, 0.4, ..., horizon_s."""
    return np.arange(1, round(horizon_s * GRID_HZ) + 1) / GRID_HZ


def reference_at(reference_xy: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Reference points (10 Hz, point i at (i + 1) / 10 s) at grid times that lie on the 10 Hz grid."""
    idx = np.round(np.asarray(t_s) * REFERENCE_HZ).astype(int) - 1
    if (idx < 0).any() or (idx >= len(reference_xy)).any():
        raise ValueError("grid time outside the reference trajectory")
    return reference_xy[idx]


def displacement_errors(pred: Prediction, reference_xy: np.ndarray, horizons_s: Sequence[float] = HORIZONS_S,
                        extrapolate: bool = False) -> Dict[str, Optional[float]]:
    """``{"ade_<h>s": .., "fde_<h>s": ..}`` for each horizon; None where the prediction does not reach h."""
    out: Dict[str, Optional[float]] = {}
    longest = max(horizons_s)
    reach = longest if extrapolate else min(longest, pred.horizon_s + _EPS)
    t = grid_times(longest)
    t = t[t <= reach + _EPS]
    err = np.linalg.norm(resample_linear(pred.t_s, pred.xy, t) - reference_at(reference_xy, t), axis=1) \
        if len(t) else np.zeros(0)
    for h in horizons_s:
        n = round(h * GRID_HZ)
        if n <= len(err):
            out[f"ade_{h:g}s"] = float(err[:n].mean())
            out[f"fde_{h:g}s"] = float(err[n - 1])
        else:
            out[f"ade_{h:g}s"] = None
            out[f"fde_{h:g}s"] = None
    return out


def paper_round(x: Optional[float]) -> str:
    """The paper's rounding: to 3 decimals, then half-up to 2 (e.g. 2.4848 → 2.485 → 2.49). None → "—"."""
    if x is None:
        return "—"
    return str(Decimal(f"{x:.3f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
