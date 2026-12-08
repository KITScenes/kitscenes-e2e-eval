"""Generate the evaluation set from a driving-instructions file and the dataset (kitscenes API).

The format is described in docs/EVAL_SET_FORMAT.md. Requires the kitscenes API
(``pip install ".[build]"``).
"""
from __future__ import annotations

import gzip
import json
import os
import warnings
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from kitscenes_e2e_eval._version import __version__
from kitscenes_e2e_eval.poses import matrix_to_pose, quat_xyzw_to_matrix

EVAL_SET_FORMAT = "kitscenes-e2e-eval/eval-set"
INSTRUCTIONS_FORMAT = "kitscenes-e2e-eval/driving-instructions"
FORMAT_VERSION = 1

HZ = 10
PAST_FRAMES = 40    # 4 s
FUTURE_FRAMES = 50  # 5 s
CAMERAS = {
    "fv_m": "camera_ring_front",
    "fv_l": "camera_ring_front_left",
    "fv_r": "camera_ring_front_right",
    "rv_m": "camera_ring_rear",
    "rv_l": "camera_ring_rear_left",
    "rv_r": "camera_ring_rear_right",
}
SCENE_INFO_FIELDS = ("city", "lidar", "rig", "time_of_day", "light", "dark", "weather", "road_surface")

DECIMALS_M = 4    # positions: 0.1 mm
DECIMALS_RAD = 6  # angles: ~0.06 mdeg


def _round_poses(poses: np.ndarray) -> list:
    poses = np.atleast_2d(poses)
    out = np.concatenate([np.round(poses[:, :3], DECIMALS_M), np.round(poses[:, 3:], DECIMALS_RAD)], axis=1)
    return (out + 0.0).tolist()  # + 0.0 turns -0.0 into 0.0


def _relative_poses(traj) -> np.ndarray:
    """(K, 6) poses of an API EgoTrajectory (base frame at the keyframe)."""
    poses = []
    for xyz, q in zip(traj.xyz_ego, traj.quat_ego):
        T = np.eye(4)
        T[:3, :3] = quat_xyzw_to_matrix(q)
        T[:3, 3] = xyz
        poses.append(matrix_to_pose(T))
    return np.array(poses)


def _plain(value):
    """numpy scalars → Python scalars (for json)."""
    return value.item() if isinstance(value, np.generic) else value


def load_driving_instructions(path: str | Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    meta = data.get("meta", {})
    if meta.get("format") != INSTRUCTIONS_FORMAT or meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: not a {INSTRUCTIONS_FORMAT} v{FORMAT_VERSION} file")
    return data


def build_record(scene, entry: dict) -> Optional[dict]:
    """One evaluation-set record, or None (with a warning) if the poses do not cover the keyframe's window."""
    kf = int(entry["keyframe"])
    frame = scene[kf]
    past = frame.past(PAST_FRAMES / HZ, step_s=1.0 / HZ)
    future = frame.future(FUTURE_FRAMES / HZ, step_s=1.0 / HZ)
    for name, traj, n in (("past", past, PAST_FRAMES), ("future", future, FUTURE_FRAMES)):
        if len(traj.valid) != n or not traj.valid.all():
            warnings.warn(f"{entry['id']}: the poses do not cover the {name} window; keyframe skipped")
            return None

    traj_past = np.vstack([_relative_poses(past), np.zeros((1, 6))])  # ends with the keyframe itself
    traj_future = _relative_poses(future)
    info = scene.info
    calib = {}
    for short, cam in CAMERAS.items():
        c = scene.rig.cameras[cam]
        calib[short] = {"K": np.asarray(c.K, dtype=np.float64).tolist(),
                        "T_base_sensor": np.asarray(c.T_base_sensor, dtype=np.float64).tolist()}
    origin = scene.origin
    return {
        "id": entry["id"],
        "scene_id": entry["scene_id"],
        "keyframe": kf,
        "split": info.split,
        "frames": {"past": list(range(kf - PAST_FRAMES, kf + 1)),
                   "future": list(range(kf + 1, kf + FUTURE_FRAMES + 1))},
        "traj_past": _round_poses(traj_past),
        "traj_future": _round_poses(traj_future),
        "keyframe_pose_world": _round_poses(matrix_to_pose(frame.T_world_base))[0],
        "map_origin": {"latitude": float(origin.lat), "longitude": float(origin.lon)},
        "command": entry["command"],
        "tags": entry["tags"],
        "scene_info": {k: _plain(getattr(info, k)) for k in SCENE_INFO_FIELDS},
        "calib": calib,
    }


def build_eval_set(instructions_path: str | Path, splits: Sequence[str],
                   root: str | Path | None = None, use_imu: bool = True,
                   ids: Optional[Sequence[str]] = None) -> dict:
    """Evaluation set (dict) for the annotated keyframes of the scenes in *splits*.

    Args:
        use_imu: Orientation of the trajectories and keyframe poses. True (the kitscenes API default):
            roll and pitch of ``poses.txt`` refined with the IMU gyro; False: ``poses.txt`` as recorded
            (the reference trajectories of the KITScenes paper). Positions are the same either way.
        ids: Keep only these keyframe ids (e.g. for a smoke-test file); all annotated keyframes if None.
    """
    import kitscenes  # optional dependency: pip install ".[build]"

    instructions = load_driving_instructions(instructions_path)
    ds = kitscenes.open(root, splits=list(splits), use_imu=use_imu)
    available = set(ds.scene_ids)
    keep = set(ids) if ids is not None else None
    if keep is not None and not keep <= {e["id"] for e in instructions["keyframes"]}:
        raise ValueError(f"ids not in {instructions_path}: {sorted(keep - {e['id'] for e in instructions['keyframes']})}")

    records, outside, skipped, no_imu = [], 0, 0, 0
    for entry in instructions["keyframes"]:
        if keep is not None and entry["id"] not in keep:
            continue
        if entry["scene_id"] not in available:
            outside += 1
            continue
        scene = ds.scene(entry["scene_id"])
        if use_imu and scene.ego_motion.source != "imu":
            no_imu += 1
            warnings.warn(f"{entry['id']}: no IMU refinement ({scene.ego_motion.reason}); poses.txt orientation used")
        record = build_record(scene, entry)
        if record is None:
            skipped += 1
        else:
            records.append(record)
    if outside:
        warnings.warn(f"{outside} annotated keyframes belong to scenes outside the splits {list(splits)} "
                      f"(or not on disk); skipped")
    if skipped:
        warnings.warn(f"{skipped} keyframes skipped because their poses are incomplete")

    meta_in = instructions["meta"]
    return {
        "meta": {
            "format": EVAL_SET_FORMAT,
            "format_version": FORMAT_VERSION,
            "name": meta_in["name"],
            "driving_instructions_version": meta_in["version"],
            "dataset_release": meta_in["dataset_release"],
            "splits": list(splits),
            "generator": f"kitscenes-e2e-eval {__version__}, kitscenes {kitscenes.__version__}",
            "orientation": "imu_refined" if use_imu else "poses_txt",
            "orientation_fallbacks": no_imu,  # keyframes whose scene has no usable IMU data
            "hz": HZ,
            "past_frames": PAST_FRAMES,
            "future_frames": FUTURE_FRAMES,
            "cameras": CAMERAS,
        },
        "records": records,
    }


def write_eval_set(eval_set: dict, path: str | Path) -> None:
    """Write as JSON: compact and gzip-compressed if *path* ends in ``.gz``, else indented (for reading)."""
    path = str(path)
    if path.endswith(".gz"):
        text = json.dumps(eval_set, separators=(",", ":")) + "\n"
        # no file name and mtime=0 in the gzip header: same content → same bytes
        with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write(text.encode())
    else:
        with open(path, "w") as f:
            f.write(json.dumps(eval_set, indent=1) + "\n")


def load_eval_set(path: str | Path) -> dict:
    """Read an evaluation set (``.json`` or ``.json.gz``) and check its format."""
    path = os.fspath(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    meta = data.get("meta", {})
    if meta.get("format") != EVAL_SET_FORMAT or meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: not a {EVAL_SET_FORMAT} v{FORMAT_VERSION} file")
    return data
