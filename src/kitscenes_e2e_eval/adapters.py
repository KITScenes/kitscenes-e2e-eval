"""Shared helpers for the inference adapters (numpy only; Python >= 3.8).

Every adapter under ``inference/`` reads the evaluation set through these functions, so the same
rule is applied the same way for every model:

- images and calibration come from the evaluation set and the dataset folder layout;
- each camera is resampled into the camera of the model's training data with the same
  rotation + intrinsics homography (:func:`virtual_camera_warp`); the target camera is
  model-specific and defined in the model's adapter;
- predictions are written in the format of docs/PREDICTION_FORMAT.md;
- the reference future is not offered here: an adapter reads only the keyframe and the frames before it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from kitscenes_e2e_eval.poses import pose_to_matrix

COMMAND_HORIZONS = ("3s", "5s")


def dataset_root(root: Optional[str] = None) -> Path:
    """The dataset root: *root*, else ``$KITSCENES_ROOT``."""
    root = root or os.environ.get("KITSCENES_ROOT")
    if not root:
        raise ValueError("dataset root unknown: pass it explicitly or set KITSCENES_ROOT")
    return Path(root)


def scene_dir(root: Path, record: dict) -> Path:
    return Path(root) / "data" / record["split"] / record["scene_id"]


def camera_name(eval_set: dict, short: str) -> str:
    """Dataset camera name of a short camera name (``fv_m`` → ``camera_ring_front``)."""
    return eval_set["meta"]["cameras"][short]


def image_path(root: Path, eval_set: dict, record: dict, short: str, frame: int) -> Path:
    """``<root>/data/<split>/<scene>/<camera>/<frame:010d>.jpg``."""
    return scene_dir(root, record) / camera_name(eval_set, short) / f"{int(frame):010d}.jpg"


def camera_calibration(record: dict, short: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(K, R, t)`` of a camera: intrinsics and the camera → base rotation and translation."""
    c = record["calib"][short]
    T = np.asarray(c["T_base_sensor"], dtype=np.float64)
    return np.asarray(c["K"], dtype=np.float64), T[:3, :3], T[:3, 3]


def virtual_camera_warp(K_src: np.ndarray, R_src: np.ndarray, K_dst: np.ndarray, R_dst: np.ndarray) -> np.ndarray:
    """(3, 3) homography from pixels of a virtual camera (K_dst, R_dst) to pixels of the real one (K_src, R_src).

    Both rotations are camera → base. A pure rotation and intrinsics change: the camera centres are
    treated as identical (the offset between them, ~0.1 m, is ignored). Use it with
    ``cv2.warpPerspective(image, H, dst_size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)``.
    """
    return K_src @ R_src.T @ R_dst @ np.linalg.inv(K_dst)


def past_poses(record: dict) -> Dict[int, np.ndarray]:
    """``{frame: (6,) pose}`` of the past frames, keyframe included (base frame at the keyframe)."""
    return {int(f): np.asarray(p, dtype=np.float64) for f, p in zip(record["frames"]["past"], record["traj_past"])}


def past_matrices(record: dict) -> Dict[int, np.ndarray]:
    """``{frame: (4, 4) transform}`` of the past frames (base frame at the keyframe)."""
    return {f: pose_to_matrix(p) for f, p in past_poses(record).items()}


def command(record: dict, horizon: str) -> str:
    """The annotated driving command for the next *horizon* (``"3s"`` or ``"5s"``)."""
    if horizon not in COMMAND_HORIZONS:
        raise ValueError(f"command horizon must be one of {COMMAND_HORIZONS}")
    return record["command"][horizon]


def prediction_record(record: dict, hz: float, xy: Iterable[Sequence[float]],
                      decimals: Optional[int] = 4) -> dict:
    """One line of a prediction file (docs/PREDICTION_FORMAT.md); points rounded to *decimals* (None: as given)."""
    def r(v):
        return float(v) if decimals is None else round(float(v), decimals)
    return {
        "scenario_id": record["scene_id"],
        "keyframe_id": int(record["keyframe"]),
        "prediction_frequency_hz": float(hz),
        "future_trajectory": [[r(p[0]), r(p[1])] for p in xy],
    }


def write_predictions(path, rows: List[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
