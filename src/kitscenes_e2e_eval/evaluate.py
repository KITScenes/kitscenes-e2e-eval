"""Evaluate a prediction file against the evaluation set."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from kitscenes_e2e_eval import collision as _collision
from kitscenes_e2e_eval.map_compliance import evaluate_map, not_evaluated
from kitscenes_e2e_eval.metrics import HORIZONS_S, MAIN_HORIZON_S, displacement_errors
from kitscenes_e2e_eval.predictions import Prediction, check_coverage

SCENARIO_HORIZON = "5s"  # the paper's per-scenario columns use the 5 s scenario annotation


def reference_xy(record: dict) -> np.ndarray:
    """(50, 2) reference trajectory (x, y) of an evaluation-set record, 10 Hz, 0.1 s ... 5.0 s."""
    return np.asarray(record["traj_future"], dtype=np.float64)[:, :2]


def _mean(values: List[Optional[float]]) -> Optional[float]:
    """Mean over all records, or None if any record has no value (horizon not reached)."""
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def evaluate(eval_set: dict, predictions: Dict[str, Prediction], extrapolate: bool = False,
             map_compliance: bool = False, root=None, collision: bool = False, workers: int = 1,
             collision_cache=None) -> dict:
    """Per-record and aggregated displacement errors, and optionally the map compliance and the collision.

    Returns ``{"n": .., "summary": {"ade_3s": .., ...}, "map": {...}, "collision": {...}, "by_scenario": {scenario: {"n": ..,
    "ade_3s": ..}}, "records": {id: {...}}}``. Every record of the evaluation set must have a prediction.
    ``map_compliance=True`` needs lanelet2 and the dataset's maps (``root``, default ``$KITSCENES_ROOT``);
    otherwise ``map`` says it was not evaluated. ``collision=True`` needs the kitscenes API and the dataset's
    lidar_top sweeps (``workers`` parallel readers, ``collision_cache`` a cache folder for the occupancy
    layers); otherwise ``collision`` says it was not evaluated.
    """
    records = eval_set["records"]
    check_coverage(predictions, (r["id"] for r in records))

    per_record = {}
    for r in records:
        per_record[r["id"]] = displacement_errors(predictions[r["id"]], reference_xy(r), HORIZONS_S,
                                                  extrapolate=extrapolate)

    keys = [f"{m}_{h}s" for h in HORIZONS_S for m in ("ade", "fde")]
    summary = {k: _mean([per_record[r["id"]][k] for r in records]) for k in keys}

    main = f"ade_{MAIN_HORIZON_S}s"
    groups = defaultdict(list)
    for r in records:
        groups[r["tags"][SCENARIO_HORIZON]["scenario"]].append(per_record[r["id"]][main])
    by_scenario = {s: {"n": len(v), main: _mean(v)} for s, v in sorted(groups.items())}

    return {"n": len(records), "extrapolate": extrapolate, "summary": summary,
            "map": evaluate_map(eval_set, predictions, root) if map_compliance else not_evaluated(),
            "collision": (_collision.evaluate_collision(eval_set, predictions, root, workers, cache_dir=collision_cache)
                          if collision
                          else _collision.not_evaluated()),
            "by_scenario": by_scenario, "records": per_record}
