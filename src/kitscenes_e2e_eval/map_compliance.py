"""Map compliance: drivable-area (strict and paved) and lanelet compliance, and the centreline distance.

Definitions in docs/METRICS.md. In short: every prediction is put on one 5 Hz grid (0.2 ... 3.0 s), linearly
interpolated from the keyframe (the origin). At every grid time the vehicle is a 5.40 x 1.95 m box centred on the
predicted point; its four corners are tested against the scene's Lanelet2 map. A keyframe is compliant if no corner
fails up to 3 s; a compliance metric is the share of compliant keyframes (%). The centreline distance is the median
over keyframes of the predicted point's distance to the nearest vehicle-lanelet centreline at 3 s.

The geometry here is numpy only; the map queries (:mod:`kitscenes_e2e_eval.lanelet_map`) need lanelet2
(``pip install ".[map]"``) and the dataset's maps.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from typing import Dict, List, Mapping, Optional

import numpy as np

from kitscenes_e2e_eval.metrics import MAIN_HORIZON_S, grid_times
from kitscenes_e2e_eval.poses import pose_to_matrix
from kitscenes_e2e_eval.predictions import Prediction

HORIZON_S = MAIN_HORIZON_S
CHECKS = ("drivable_strict", "drivable_paved", "lanelet")
MAP_METRICS = (
    f"drivable_compliance_strict_{HORIZON_S}s",  # % keyframes whose footprint stays on vehicle lanelets up to 3 s
    f"drivable_compliance_paved_{HORIZON_S}s",   # ... on paved road (bicycle, emergency, bus lanes too)
    f"lanelet_compliance_{HORIZON_S}s",          # ... follows the lanelet routing graph
    f"centerline_dist_{HORIZON_S}s",             # median distance to the nearest vehicle-lanelet centreline at 3 s (m)
)
NOT_EVALUATED_MESSAGE = ("map compliance not evaluated (needs lanelet2 and the dataset's maps: "
                         "pip install \".[map]\", then --map with --root or $KITSCENES_ROOT)")

# Vehicle box around the predicted point (the top lidar, roughly the centre of the car), metres. The recording car,
# a BMW 7 Series G12 (long wheelbase), is 5.24-5.26 x 1.90 m without mirrors: the box is slightly conservative.
FOOTPRINT_FRONT_M = 2.7
FOOTPRINT_REAR_M = 2.7
FOOTPRINT_HALF_WIDTH_M = 0.975
CORNERS = ("fl", "fr", "bl", "br")
HEADING_WINDOW = 5         # heading: from the mean of the previous 5 points (keyframe included) to the point
HEADING_MIN_DISP_M = 0.1   # below this displacement the previous heading is kept (standing vehicle)
_EPS = 1e-9


def map_grid(pred: Prediction, horizon_s: float = HORIZON_S) -> Optional[np.ndarray]:
    """(n, 2) predicted points on the 5 Hz grid up to ``horizon_s``, linearly interpolated between the keyframe
    (0, 0) at t = 0 and the prediction's points; None if the prediction does not reach ``horizon_s``.
    Grid times that coincide with predicted points take them unchanged; nothing is extrapolated."""
    if pred.horizon_s + _EPS < horizon_s:
        return None
    t = np.concatenate([[0.0], pred.t_s])
    xy = np.vstack([np.zeros((1, 2)), pred.xy])
    t_new = grid_times(horizon_s)
    return np.stack([np.interp(t_new, t, xy[:, k]) for k in range(2)], axis=1)


def to_world(local_xy: np.ndarray, keyframe_pose_world) -> np.ndarray:
    """(n, 2) map-frame x, y of base-frame points at the keyframe (z = 0 in the base frame)."""
    T = pose_to_matrix(keyframe_pose_world)
    local = np.column_stack([np.asarray(local_xy, dtype=np.float64)[:, :2], np.zeros(len(local_xy))])
    return (local @ T[:3, :3].T + T[:3, 3])[:, :2]


def keyframe_heading(keyframe_pose_world) -> float:
    """Map-frame heading of the vehicle's x axis at the keyframe (projected onto the ground plane)."""
    forward = pose_to_matrix(keyframe_pose_world)[:3, 0]
    return float(np.arctan2(forward[1], forward[0]))


def headings(world_xy: np.ndarray, keyframe_xy, keyframe_yaw: float) -> np.ndarray:
    """Per point: direction from the mean of the previous ``HEADING_WINDOW`` points (keyframe included) to the
    point; below ``HEADING_MIN_DISP_M`` the previous heading is kept, starting from ``keyframe_yaw``."""
    xy = np.asarray(world_xy, dtype=np.float64)[:, :2]
    prior = np.vstack([np.asarray(keyframe_xy, dtype=np.float64)[:2], xy])
    out = np.empty(len(xy))
    prev = keyframe_yaw
    for i in range(len(xy)):
        d = xy[i] - prior[max(0, i + 1 - HEADING_WINDOW):i + 1].mean(axis=0)
        out[i] = prev if np.hypot(d[0], d[1]) < HEADING_MIN_DISP_M else np.arctan2(d[1], d[0])
        prev = out[i]
    return out


def footprint_corners(world_xy: np.ndarray, yaw: np.ndarray, front: float = FOOTPRINT_FRONT_M,
                      rear: float = FOOTPRINT_REAR_M, half_width: float = FOOTPRINT_HALF_WIDTH_M
                      ) -> Dict[str, np.ndarray]:
    """``{"fl", "fr", "bl", "br": (n, 2)}`` corners of the vehicle box at each point."""
    xy = np.asarray(world_xy, dtype=np.float64)[:, :2]
    c, s = np.cos(yaw), np.sin(yaw)
    out = {}
    for name, fwd, left in (("fl", front, half_width), ("fr", front, -half_width),
                            ("bl", -rear, half_width), ("br", -rear, -half_width)):
        out[name] = np.stack([xy[:, 0] + fwd * c - left * s, xy[:, 1] + fwd * s + left * c], axis=1)
    return out


def first_failure_s(ok: Mapping[str, List[bool]], t_s: np.ndarray) -> Optional[float]:
    """Earliest grid time at which any corner fails, or None if none does."""
    for i, t in enumerate(t_s):
        if not all(ok[c][i] for c in ok):
            return float(round(t, 3))
    return None


def evaluate_record(lanelet_map, record: dict, pred: Prediction) -> Optional[dict]:
    """``{"first_failure_s": {check: t or None}, "centerline_dist_3s": m}`` for one keyframe, or None if the
    prediction does not reach the horizon. ``lanelet_map``: a :class:`~kitscenes_e2e_eval.lanelet_map.LaneletMap`."""
    local = map_grid(pred)
    if local is None:
        return None
    pose = record["keyframe_pose_world"]
    world = to_world(local, pose)
    corners = footprint_corners(world, headings(world, pose[:2], keyframe_heading(pose)))
    t = grid_times(HORIZON_S)
    ok = {
        "drivable_strict": {c: lanelet_map.drivable(p) for c, p in corners.items()},
        "drivable_paved": {c: lanelet_map.drivable(p, paved=True) for c, p in corners.items()},
        "lanelet": {c: [lab == "valid" for lab in lanelet_map.routing_labels(p)] for c, p in corners.items()},
    }
    return {"first_failure_s": {k: first_failure_s(v, t) for k, v in ok.items()},
            f"centerline_dist_{HORIZON_S}s": float(lanelet_map.centerline_distance(world[-1:])[0])}


def summarize(per_record: Mapping[str, Optional[dict]]) -> Dict[str, Optional[float]]:
    """Aggregate over keyframes; every metric is None if any keyframe has no value (horizon not reached)."""
    values = list(per_record.values())
    if not values or any(v is None for v in values):
        return {m: None for m in MAP_METRICS}
    out: Dict[str, Optional[float]] = {}
    for check, metric in zip(CHECKS, MAP_METRICS):
        out[metric] = 100.0 * float(np.mean([v["first_failure_s"][check] is None for v in values]))
    cl = [v[f"centerline_dist_{HORIZON_S}s"] for v in values]
    out[MAP_METRICS[3]] = None if any(np.isnan(cl)) else float(np.median(cl))
    return out


def not_evaluated() -> dict:
    return {"evaluated": False, "note": NOT_EVALUATED_MESSAGE, **{m: None for m in MAP_METRICS}}


def evaluate_map_many(eval_set: dict, predictions: Mapping[str, Mapping[str, Prediction]], root=None,
                      progress: bool = False) -> Dict[str, dict]:
    """Map compliance of several prediction files, ``{name: result}``; each scene's map is loaded once.

    ``predictions``: ``{name: {record id: Prediction}}``, each covering the evaluation set (as checked by
    :func:`~kitscenes_e2e_eval.evaluate.evaluate`). ``root``: dataset root (default ``$KITSCENES_ROOT``).
    """
    from kitscenes_e2e_eval.lanelet_map import LaneletMap, map_path

    by_scene = defaultdict(list)
    for r in eval_set["records"]:
        by_scene[(r["split"], r["scene_id"])].append(r)
    per_record: Dict[str, Dict[str, Optional[dict]]] = {name: {} for name in predictions}
    parse_errors = {}
    for i, ((split, scene_id), records) in enumerate(sorted(by_scene.items()), 1):
        origin = records[0]["map_origin"]
        lanelet_map = LaneletMap(map_path(root, split, scene_id), origin["latitude"], origin["longitude"])
        if lanelet_map.parse_errors:
            parse_errors[scene_id] = len(lanelet_map.parse_errors)
        for r in records:
            for name, preds in predictions.items():
                per_record[name][r["id"]] = evaluate_record(lanelet_map, r, preds[r["id"]])
        if progress:
            print(f"\rmaps: {i}/{len(by_scene)}", end="", flush=True, file=sys.stderr)
    if progress:
        print(file=sys.stderr)
    return {name: {"evaluated": True, **summarize(recs), "maps_with_parse_errors": parse_errors,
                   "records": recs} for name, recs in per_record.items()}


def evaluate_map(eval_set: dict, predictions: Mapping[str, Prediction], root=None, progress: bool = False) -> dict:
    """Map compliance of one prediction file (see :func:`evaluate_map_many`)."""
    return evaluate_map_many(eval_set, {"_": predictions}, root, progress)["_"]
