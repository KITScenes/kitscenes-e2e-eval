"""KITScenes inputs for NVIDIA's Alpamayo models (Alpamayo 1, Alpamayo 1.5, Alpamayo 2 Edge).

What the adapter does, following the rule of inference/README.md:

- **Cameras:** every camera that a model reads is rendered as a virtual camera of NVIDIA's rig (1920x1080,
  f-theta lens). ``RIG`` (make_rig.py, load_rig) is a typical PhysicalAI-AV calibration: per camera the median
  of the mounting yaw, the principal point and the f-theta polynomial over the clips of the most common rig.
  Pitch and roll are left at 0 and the camera positions are ignored (pure rotation, as for the other models).
  Two ways to fill a virtual camera:
    - ``single``: from the one KITScenes ring camera assigned to it (``SOURCE``), as for every other model;
      what that camera does not see stays black.
    - ``stitched``: every pixel from the ring camera that sees its ray closest to its optical axis.
- **Ego history:** the past poses in the base frame at the keyframe (x forward, y left, z up), as NVIDIA's
  loaders give them (positions and 3x3 rotations relative to the pose at t0).
- **Driving command:** only as navigation text ("Turn left" / "Turn right" / "Continue straight", NVIDIA's
  wording), from the 5 s command, with the same three classes as for the other models.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

from kitscenes_e2e_eval.adapters import camera_calibration, image_path, past_matrices

WIDTH, HEIGHT = 1920, 1080        # PhysicalAI-AV cameras are 1080p

# NVIDIA camera id (as in the upstream loaders) -> (name, mounting yaw in deg (left positive), cx, cy, backward
# f-theta polynomial theta(r) = b1 r + b2 r^2 + b3 r^3 + b4 r^4 (r: pixel distance from (cx, cy), theta in rad)).
# Filled by load_rig() from the JSON that make_rig.py writes from your copy of PhysicalAI-AV: the calibration is
# part of that dataset, whose licence does not allow passing it on, so it is not in this repository.
RIG: Dict[int, tuple] = {}


def load_rig(path) -> None:
    """Read the rig JSON of make_rig.py into ``RIG``."""
    cams = json.loads(Path(path).read_text())["cameras"]
    RIG.clear()
    RIG.update({int(k): (c["name"], float(c["yaw_deg"]), float(c["cx"]), float(c["cy"]), tuple(c["bw_poly"]))
                for k, c in cams.items()})
    _remap.cache_clear()


# For ``single``: the KITScenes ring camera (60 deg apart, 87 deg FOV) on the same side that covers most of each
# NVIDIA camera (for the rear side cameras, the side and the rear ring camera cover about the same share).
SOURCE = {0: "fv_l", 1: "fv_m", 2: "fv_r", 3: "rv_l", 4: "rv_m", 5: "rv_r", 6: "fv_m"}
RING = ("fv_m", "fv_l", "fv_r", "rv_m", "rv_l", "rv_r")
CAMERA_MODES = ("single", "stitched")

NAV_TEXT = {"turn left": "Turn left", "u-turn": "Turn left", "turn right": "Turn right"}
NAV_DEFAULT = "Continue straight"   # drive straight on, lane changes, overtaking (as for the other models)


def nav_text(command: str) -> str:
    return NAV_TEXT.get(command, NAV_DEFAULT)


def target_rays(camera_id: int) -> np.ndarray:
    """(H, W, 3) unit rays of the virtual camera's pixels in the base frame."""
    if not RIG:
        raise RuntimeError("no camera rig loaded: run make_rig.py on PhysicalAI-AV, then load_rig(<its JSON>)")
    _, yaw, cx, cy, b = RIG[camera_id]
    u, v = np.meshgrid(np.arange(WIDTH) - cx, np.arange(HEIGHT) - cy)
    r = np.hypot(u, v)
    theta = r * (b[0] + r * (b[1] + r * (b[2] + r * b[3])))      # f-theta: angle to the optical axis
    s = np.where(r > 0, np.sin(theta) / np.maximum(r, 1e-12), b[0])
    rays_cam = np.stack([u * s, v * s, np.cos(theta)], axis=-1)  # x right, y down, z forward
    c, si = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[si, 0.0, c], [-c, 0.0, si], [0.0, -1.0, 0.0]])  # camera -> base (columns: x, y, z axes)
    return rays_cam @ R.T


@lru_cache(maxsize=64)
def _remap(camera_id: int, mode: str, calib_key: Tuple) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Per source camera: (short name, map_x, map_y, mask) for cv2.remap."""
    calib = dict(calib_key)
    rays = target_rays(camera_id)
    sources = (SOURCE[camera_id],) if mode == "single" else RING
    best_cos = np.full(rays.shape[:2], -np.inf)
    best = np.full(rays.shape[:2], -1, dtype=np.int64)
    maps = []
    for i, short in enumerate(sources):
        K, R, w, h = calib[short]
        local = rays @ np.asarray(R)                                # base -> camera: R.T @ ray
        z = local[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.asarray(K) @ np.moveaxis(local, -1, 0).reshape(3, -1)
            x = (px[0] / px[2]).reshape(z.shape)
            y = (px[1] / px[2]).reshape(z.shape)
        valid = (z > 1e-6) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
        better = valid & (z > best_cos)                              # z = cos(angle to the optical axis)
        best_cos[better] = z[better]
        best[better] = i
        maps.append((short, np.where(valid, x, -1).astype(np.float32), np.where(valid, y, -1).astype(np.float32)))
    return [(short, mx, my, best == i) for i, (short, mx, my) in enumerate(maps) if (best == i).any()]


def _calib_key(record: dict, image_sizes: Dict[str, Tuple[int, int]]) -> Tuple:
    out = []
    for short in RING:
        K, R, _ = camera_calibration(record, short)
        w, h = image_sizes[short]
        out.append((short, (tuple(map(tuple, K)), tuple(map(tuple, R)), w, h)))
    return tuple(out)


@lru_cache(maxsize=48)   # one keyframe reads each source image for several virtual cameras
def _read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render(root, eval_set: dict, record: dict, camera_id: int, frame: int, mode: str) -> np.ndarray:
    """(H, W, 3) uint8 RGB image of NVIDIA camera *camera_id* at dataset frame *frame*."""
    if mode not in CAMERA_MODES:
        raise ValueError(f"camera mode must be one of {CAMERA_MODES}")
    needed = (SOURCE[camera_id],) if mode == "single" else RING
    images = {short: _read_rgb(str(image_path(root, eval_set, record, short, frame))) for short in needed}
    sizes = {short: (img.shape[1], img.shape[0]) for short, img in images.items()}
    first = next(iter(sizes.values()))
    sizes = {short: sizes.get(short, first) for short in RING}
    key = _calib_key(record, sizes)
    out = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for short, mx, my, mask in _remap(camera_id, mode, key):
        warped = cv2.remap(images[short], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out[mask] = warped[mask]
    return out


def ego_history(record: dict, steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """(steps, 3) positions and (steps, 3, 3) rotations at 10 Hz, oldest first, ending at the keyframe."""
    mats = past_matrices(record)
    kf = int(record["keyframe"])
    frames = [kf - steps + 1 + i for i in range(steps)]
    T = np.stack([mats[f] for f in frames])
    if not np.allclose(T[-1], np.eye(4), atol=1e-6):
        raise ValueError(f"{record['id']}: keyframe pose is not the identity")
    return T[:, :3, 3], T[:, :3, :3]


def frames_before(record: dict, offsets_s: Sequence[float]) -> List[int]:
    """Dataset frames at the given offsets (s, <= 0) from the keyframe (10 Hz)."""
    return [int(record["keyframe"]) + int(round(o * 10)) for o in offsets_s]
