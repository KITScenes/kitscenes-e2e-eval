"""Collision: the predicted vehicle box against the recorded lidar, as a non-reactive log replay.

Definitions in docs/METRICS.md. In short: the prediction is put on the 5 Hz grid of the map compliance
(0.2 ... 3.0 s, from the keyframe), with the same 5.40 x 1.95 m box and the same heading rule. At every grid
time t the box is placed in the recorded scene at t: the top-lidar sweep of frame keyframe + 10 t, in the base
frame of the recorded vehicle at that frame. Obstacles are the sweep's points 0.55-2.05 m above the road
(-1.5 ... 0 m relative to the top lidar), binned into 0.25 m cells; a
cell with at least 3 points is occupied, except inside the recorded vehicle's own box. A keyframe collides at
the first grid time at which an occupied cell centre lies inside the predicted box; collision-free is the share
of keyframes without collision up to 3 s (%). The other road users move as recorded: they do not react to the
prediction, so a slower prediction can be hit from behind (direction "rear").

The geometry here is numpy only; reading the sweeps needs the kitscenes API (``pip install ".[collision]"``) and
the dataset's lidar_top sweeps.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from kitscenes_e2e_eval.map_compliance import (FOOTPRINT_FRONT_M, FOOTPRINT_HALF_WIDTH_M, FOOTPRINT_REAR_M,
                                               headings, map_grid)
from kitscenes_e2e_eval.metrics import GRID_HZ, MAIN_HORIZON_S, REFERENCE_HZ, grid_times
from kitscenes_e2e_eval.poses import pose_to_matrix
from kitscenes_e2e_eval.predictions import Prediction

HORIZON_S = MAIN_HORIZON_S
COLLISION_METRICS = (f"collision_free_{HORIZON_S}s",)  # % keyframes without collision up to 3 s
DIRECTIONS = ("frontal", "rear", "mixed_or_side")
NOT_EVALUATED_MESSAGE = ("collision not evaluated (needs the kitscenes API and the dataset's lidar_top sweeps: "
                         "pip install \".[collision]\", then --collision with --root or $KITSCENES_ROOT)")

LIDAR = "lidar_top"
Z_MIN_M, Z_MAX_M = -1.5, 0.0  # obstacle band relative to the top lidar (about 2.05 m above the road)
CELL_M = 0.25                 # occupancy cells, aligned with the base frame's origin
MIN_POINTS_PER_CELL = 3
_EPS = 1e-9


# --- geometry (numpy only) ---------------------------------------------------------------------------------

def in_box(xy: np.ndarray, center, yaw: float, front: float = FOOTPRINT_FRONT_M, rear: float = FOOTPRINT_REAR_M,
           half_width: float = FOOTPRINT_HALF_WIDTH_M) -> np.ndarray:
    """(n,) bool: points inside (or on the edge of) the vehicle box at ``center`` heading ``yaw``."""
    d = np.asarray(xy, dtype=np.float64)[:, :2] - np.asarray(center, dtype=np.float64)[:2]
    c, s = np.cos(yaw), np.sin(yaw)
    lon = d[:, 0] * c + d[:, 1] * s
    lat = -d[:, 0] * s + d[:, 1] * c
    return (lon <= front + _EPS) & (lon >= -rear - _EPS) & (np.abs(lat) <= half_width + _EPS)


def occupied_cells(points: np.ndarray) -> np.ndarray:
    """(m, 2) centres of the occupied cells of one sweep (base frame of the recorded vehicle, metres).

    ``points``: (n, >=3) measured points.
    Keeps the points of the obstacle band, counts them per cell and drops the cells inside the recorded
    vehicle's own box (returns off its body and mirrors).
    """
    p = np.asarray(points, dtype=np.float64)
    keep = (p[:, 2] >= Z_MIN_M) & (p[:, 2] <= Z_MAX_M)
    if not keep.any():
        return np.zeros((0, 2))
    idx = np.floor(p[keep, :2] / CELL_M).astype(np.int64)
    cells, counts = np.unique(idx, axis=0, return_counts=True)
    centres = (cells[counts >= MIN_POINTS_PER_CELL] + 0.5) * CELL_M
    return centres[~in_box(centres, (0.0, 0.0), 0.0)]


def box_in_recorded_frame(local_xy: np.ndarray, yaw: np.ndarray, recorded_poses: np.ndarray):
    """Predicted centres and headings (keyframe base frame) in the base frames of the recorded vehicle.

    ``recorded_poses``: (n, 6) recorded poses ``[x, y, z, roll, pitch, yaw]`` at the same times, in the
    keyframe base frame. The predicted point lies on the keyframe's ground plane (z = 0).
    """
    centres, yaws = np.empty((len(local_xy), 2)), np.empty(len(local_xy))
    for i, (xy, h, pose) in enumerate(zip(local_xy, yaw, recorded_poses)):
        T = pose_to_matrix(pose)
        R_inv = T[:3, :3].T
        centres[i] = (R_inv @ (np.array([xy[0], xy[1], 0.0]) - T[:3, 3]))[:2]
        fwd = R_inv @ np.array([np.cos(h), np.sin(h), 0.0])
        yaws[i] = np.arctan2(fwd[1], fwd[0])
    return centres, yaws


def direction(cells: np.ndarray, center, yaw: float) -> str:
    """Side of the box the colliding cells are on: "frontal" (ahead of its centre), "rear" or "mixed_or_side"."""
    proj = (cells[:, 0] - center[0]) * np.cos(yaw) + (cells[:, 1] - center[1]) * np.sin(yaw)
    front, rear = bool((proj > 0).any()), bool((proj < 0).any())
    if front and not rear:
        return "frontal"
    if rear and not front:
        return "rear"
    return "mixed_or_side"


def first_collision(centres: np.ndarray, yaws: np.ndarray, occupancy: Sequence[Optional[np.ndarray]],
                    t_s: np.ndarray) -> dict:
    """``{"first_collision_s": t or None, "direction": str or None}``; ``occupancy[i]`` is None if the
    sweep at ``t_s[i]`` is missing (that time is not checked and listed in ``"unchecked_s"``)."""
    out = {"first_collision_s": None, "direction": None}
    unchecked = []
    for c, h, occ, t in zip(centres, yaws, occupancy, t_s):
        if occ is None:
            unchecked.append(float(round(t, 3)))
            continue
        hit = occ[in_box(occ, c, h)] if len(occ) else occ
        if len(hit):
            out = {"first_collision_s": float(round(t, 3)), "direction": direction(hit, c, h)}
            break
    if unchecked:
        out["unchecked_s"] = unchecked
    return out


def evaluate_record(record: dict, pred: Prediction, occupancy: Sequence[Optional[np.ndarray]]) -> Optional[dict]:
    """Collision result of one keyframe, or None if the prediction does not reach the horizon.
    ``occupancy``: :func:`occupied_cells` of the sweeps at the grid times (see :func:`grid_frames`)."""
    local = map_grid(pred, HORIZON_S)
    if local is None:
        return None
    yaw = headings(local, (0.0, 0.0), 0.0)
    offsets = np.round(grid_times(HORIZON_S) * REFERENCE_HZ).astype(int)
    recorded = np.asarray(record["traj_future"], dtype=np.float64)[offsets - 1]
    centres, yaws = box_in_recorded_frame(local, yaw, recorded)
    return first_collision(centres, yaws, occupancy, grid_times(HORIZON_S))


def grid_frames(record: dict) -> List[int]:
    """Frame indices of the grid times: keyframe + 2, + 4, ..., + 30."""
    step = round(REFERENCE_HZ / GRID_HZ)
    return [int(record["keyframe"]) + step * k for k in range(1, round(HORIZON_S * GRID_HZ) + 1)]


def summarize(per_record: Mapping[str, Optional[dict]]) -> dict:
    """Aggregate over keyframes; None if any keyframe has no value (horizon not reached)."""
    values = list(per_record.values())
    if not values or any(v is None for v in values):
        return {COLLISION_METRICS[0]: None, "collisions_by_direction": None}
    hits = [v for v in values if v["first_collision_s"] is not None]
    return {COLLISION_METRICS[0]: 100.0 * (1.0 - len(hits) / len(values)),
            "collisions_by_direction": {d: sum(v["direction"] == d for v in hits) for d in DIRECTIONS}}


def not_evaluated() -> dict:
    return {"evaluated": False, "note": NOT_EVALUATED_MESSAGE, COLLISION_METRICS[0]: None,
            "collisions_by_direction": None}


# --- sweeps through the kitscenes API ----------------------------------------------------------------------

def sweep_occupancy(frame) -> Optional[np.ndarray]:
    """:func:`occupied_cells` of a kitscenes frame's top-lidar sweep, None if the frame has no sweep.

    The sweep is motion-compensated (deskewed) to the frame time. The returns off the vehicle's own body are
    dropped before, in the sweep as measured: deskewing would move them out of the vehicle's box.
    """
    raw = frame.lidar(LIDAR, deskew=False, missing="none")
    if raw is None:
        return None
    on_body = in_box(raw.xyz, (0.0, 0.0), 0.0)
    cloud = frame.lidar(LIDAR, deskew=True)  # the same rows as the raw sweep
    return occupied_cells(cloud.xyz[~on_body])


@lru_cache(maxsize=None)
def _dataset(root: str, split: str, use_imu: bool):
    import kitscenes  # optional dependency: pip install ".[collision]"

    return kitscenes.open(root, splits=[split], use_imu=use_imu)


# --- cache of the occupancy layers -------------------------------------------------------------------------
# The layers depend only on the recorded scene and the parameters below, not on the predictions (every model is
# checked on the same grid), so they can be computed once and reused. One compressed .npz per keyframe with the
# occupied cell indices (int16) of each grid time, in a folder per parameter set.

CACHE_FORMAT = 1


def default_cache_dir() -> Path:
    """``$XDG_CACHE_HOME/kitscenes-e2e-eval/collision`` (default ``~/.cache/...``)."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "kitscenes-e2e-eval" / "collision"


def cache_params(eval_set: dict) -> dict:
    """Everything the occupancy layers depend on (the kitscenes API version is recorded, not part of the key)."""
    meta = eval_set["meta"]
    return {"format": CACHE_FORMAT, "lidar": LIDAR, "deskew": True, "z_band_m": [Z_MIN_M, Z_MAX_M], "cell_m": CELL_M,
            "min_points_per_cell": MIN_POINTS_PER_CELL,
            "vehicle_box_m": [FOOTPRINT_FRONT_M, FOOTPRINT_REAR_M, FOOTPRINT_HALF_WIDTH_M],
            "grid_hz": GRID_HZ, "horizon_s": HORIZON_S, "dataset_release": meta.get("dataset_release"),
            "orientation": meta.get("orientation", "imu_refined")}


def cache_folder(cache_dir, eval_set: dict) -> Path:
    """``<cache_dir>/<hash of the parameters>``, created with a ``params.json`` that lists them."""
    params = cache_params(eval_set)
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    folder = Path(cache_dir) / key
    folder.mkdir(parents=True, exist_ok=True)
    info = folder / "params.json"
    if not info.exists():
        try:
            import kitscenes
            params["kitscenes_api"] = kitscenes.__version__
        except ImportError:
            pass
        _atomic_write(info, lambda f: f.write(json.dumps(params, indent=1).encode()))
    return folder


def _atomic_write(path: Path, write) -> None:
    """Write through a temporary file and rename, so parallel or interrupted runs never leave a partial file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _save_layers(path: Path, layers: Sequence[Optional[np.ndarray]]) -> None:
    arrays = {"missing": np.array([occ is None for occ in layers])}
    for i, occ in enumerate(layers):
        arrays[f"t{i}"] = (np.zeros((0, 2), np.int16) if occ is None
                           else np.round(occ / CELL_M - 0.5).astype(np.int16))  # centres are (index + 0.5) * cell
    _atomic_write(path, lambda f: np.savez_compressed(f, **arrays))


def _load_layers(path: Path) -> List[Optional[np.ndarray]]:
    with np.load(path) as d:
        return [None if missing else (d[f"t{i}"].astype(np.float64) + 0.5) * CELL_M
                for i, missing in enumerate(d["missing"])]


def _record_occupancy(args):
    root, split, scene_id, frames, use_imu, cache_file = args
    if cache_file is not None and cache_file.exists():
        return _load_layers(cache_file)
    if root is None:
        from kitscenes_e2e_eval.adapters import dataset_root
        root = str(dataset_root())  # raises with a clear message if unknown
    scene = _dataset(root, split, use_imu).scene(scene_id)
    layers = [sweep_occupancy(scene[f]) for f in frames]
    if cache_file is not None:
        _save_layers(cache_file, layers)
    return layers


def evaluate_collision_many(eval_set: dict, predictions: Mapping[str, Mapping[str, Prediction]], root=None,
                            workers: int = 1, progress: bool = False, cache_dir=None) -> Dict[str, dict]:
    """Collision of several prediction files, ``{name: result}``; every sweep is read once.

    ``predictions``: ``{name: {record id: Prediction}}``, each covering the evaluation set. ``root``: dataset
    root (default ``$KITSCENES_ROOT``). The sweeps are deskewed with the orientation of the evaluation set
    (``meta.orientation``), the same poses as its reference trajectories. ``workers`` > 1 reads them in
    parallel processes. ``cache_dir``: if given, the occupancy layers are read from there, and computed and
    stored there where missing (:func:`cache_folder`); the results are the same as without.
    """
    root = root or os.environ.get("KITSCENES_ROOT")
    use_imu = eval_set["meta"].get("orientation", "imu_refined") == "imu_refined"
    folder = cache_folder(cache_dir, eval_set) if cache_dir is not None else None
    records = eval_set["records"]
    jobs = [(root, r["split"], r["scene_id"], grid_frames(r), use_imu,
             None if folder is None else folder / f"{r['id']}.npz") for r in records]
    per_record: Dict[str, Dict[str, Optional[dict]]] = {name: {} for name in predictions}

    def consume(i, record, occupancy):
        for name, preds in predictions.items():
            per_record[name][record["id"]] = evaluate_record(record, preds[record["id"]], occupancy)
        if progress:
            print(f"\rlidar: {i}/{len(records)}", end="", flush=True, file=sys.stderr)

    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            for i, (r, occ) in enumerate(zip(records, pool.map(_record_occupancy, jobs, chunksize=4)), 1):
                consume(i, r, occ)
    else:
        for i, (r, job) in enumerate(zip(records, jobs), 1):
            consume(i, r, _record_occupancy(job))
    if progress:
        print(file=sys.stderr)
    return {name: {"evaluated": True, **summarize(recs), "records": recs} for name, recs in per_record.items()}


def evaluate_collision(eval_set: dict, predictions: Mapping[str, Prediction], root=None, workers: int = 1,
                       progress: bool = False, cache_dir=None) -> dict:
    """Collision of one prediction file (see :func:`evaluate_collision_many`)."""
    return evaluate_collision_many(eval_set, {"_": predictions}, root, workers, progress, cache_dir)["_"]
