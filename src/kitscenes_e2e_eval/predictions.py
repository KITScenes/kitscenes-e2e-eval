"""Prediction files: JSON Lines, one keyframe per line (format: docs/PREDICTION_FORMAT.md).

    {"scenario_id": "<scene id>", "keyframe_id": 40, "prediction_frequency_hz": 2.0,
     "future_trajectory": [[x, y], [x, y], ...]}

Points are in the base frame at the keyframe (x forward, y left, metres), point ``i`` at
``(i + 1) / prediction_frequency_hz`` seconds after the keyframe; a third value per point (z) is
allowed and ignored.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

REQUIRED_KEYS = ("scenario_id", "keyframe_id", "prediction_frequency_hz", "future_trajectory")


@dataclass(frozen=True)
class Prediction:
    """One predicted trajectory: ``xy`` (N, 2), point i at ``(i + 1) / hz`` s after the keyframe."""

    id: str
    hz: float
    xy: np.ndarray

    @property
    def horizon_s(self) -> float:
        return len(self.xy) / self.hz

    @property
    def t_s(self) -> np.ndarray:
        return np.arange(1, len(self.xy) + 1) / self.hz


def keyframe_token(scenario_id: str, keyframe) -> str:
    """The evaluation set's record id ``<scene id>_<keyframe:04d>``."""
    return f"{scenario_id}_{int(keyframe):04d}"


def parse_prediction(record: dict, where: str = "") -> Prediction:
    """Validate one JSON record and return it as a :class:`Prediction`."""
    for key in REQUIRED_KEYS:
        if key not in record:
            raise ValueError(f"{where}missing key {key!r}")
    try:
        keyframe = int(record["keyframe_id"])
    except (TypeError, ValueError):
        raise ValueError(f"{where}keyframe_id must be an integer, got {record['keyframe_id']!r}") from None
    hz = float(record["prediction_frequency_hz"])
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"{where}prediction_frequency_hz must be > 0, got {hz}")
    traj = np.asarray(record["future_trajectory"], dtype=np.float64)
    if traj.ndim != 2 or traj.shape[1] not in (2, 3):
        raise ValueError(f"{where}future_trajectory must be a list of [x, y] or [x, y, z] points")
    if len(traj) < 2:
        raise ValueError(f"{where}future_trajectory needs at least 2 points")
    if not np.isfinite(traj).all():
        raise ValueError(f"{where}future_trajectory contains NaN or inf")
    return Prediction(id=keyframe_token(record["scenario_id"], keyframe), hz=hz, xy=traj[:, :2].copy())


def iter_jsonl(path: str | Path) -> Iterable[tuple[int, dict]]:
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield lineno, json.loads(line)
                except json.JSONDecodeError as err:
                    raise ValueError(f"{path}:{lineno}: invalid JSON: {err}") from None


def load_predictions(path: str | Path) -> Dict[str, Prediction]:
    """Read a prediction file; ``{record id: Prediction}``. Duplicate keyframes are an error."""
    out: Dict[str, Prediction] = {}
    for lineno, record in iter_jsonl(path):
        pred = parse_prediction(record, where=f"{path}:{lineno}: ")
        if pred.id in out:
            raise ValueError(f"{path}:{lineno}: second prediction for {pred.id}")
        out[pred.id] = pred
    return out


def check_coverage(predictions: Dict[str, Prediction], record_ids: Iterable[str]) -> None:
    """Every record of the evaluation set needs exactly one prediction; predictions for other keyframes are an error."""
    want = set(record_ids)
    missing, extra = want - set(predictions), set(predictions) - want
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"{len(missing)} keyframes of the evaluation set have no prediction "
                       f"(e.g. {sorted(missing)[0]})")
        if extra:
            msg.append(f"{len(extra)} predictions are for keyframes outside the evaluation set "
                       f"(e.g. {sorted(extra)[0]})")
        raise ValueError("; ".join(msg))
