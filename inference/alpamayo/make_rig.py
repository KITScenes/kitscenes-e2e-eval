"""Typical PhysicalAI-AV camera rig for the Alpamayo adapter, read from your own copy of the dataset.

The KITScenes cameras are rendered as virtual cameras of NVIDIA's rig (kitscenes_alpamayo.py). Its calibration
is part of the PhysicalAI-AV dataset, whose licence does not allow passing it on, so it is not in this
repository: run this script on your copy of the dataset and give its output to run_alpamayo.py (--rig).

Per camera: the median over the clips of the mounting yaw (sensor_extrinsics), the principal point and the
backward f-theta polynomial (camera_intrinsics). The clips do not all share one rig, so the medians are taken
over the clips whose front wide camera has its principal point within RADIUS_PX of the most common one, which
keeps them from mixing rigs. Pitch and roll are not used.

    python make_rig.py --paiav /path/to/physicalai-av --out paiav_rig.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

CAMERAS = {   # NVIDIA camera id (as in the upstream loaders) -> name
    0: "camera_cross_left_120fov", 1: "camera_front_wide_120fov", 2: "camera_cross_right_120fov",
    3: "camera_rear_left_70fov", 4: "camera_rear_tele_30fov", 5: "camera_rear_right_70fov",
    6: "camera_front_tele_30fov",
}
RADIUS_PX = 50.0   # px: front wide principal points this close belong to the same rig


def read(folder: Path, every: int) -> pd.DataFrame:
    files = sorted(folder.glob("*.parquet"))[::every]
    if not files:
        raise FileNotFoundError(f"no parquet files in {folder}")
    return pd.concat(map(pd.read_parquet, files))


def yaw_deg(row) -> float:
    axis = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix() @ [0.0, 0.0, 1.0]  # optical axis
    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--paiav", required=True, help="PhysicalAI-AV root (contains calibration/)")
    p.add_argument("--out", required=True, help="output JSON")
    p.add_argument("--every", type=int, default=10, help="read every n-th chunk (the medians are stable)")
    args = p.parse_args()

    calib = Path(args.paiav) / "calibration"
    intr = read(calib / "camera_intrinsics", args.every)
    extr = read(calib / "sensor_extrinsics", args.every)
    front = intr.xs(CAMERAS[1], level="camera_name")
    pp = front[["cx", "cy"]].to_numpy()
    points, counts = np.unique(pp.round(), axis=0, return_counts=True)
    near = np.linalg.norm(points[:, None] - points[None], axis=-1) <= RADIUS_PX
    centre = points[np.argmax(near @ counts)]          # the principal point with the most clips around it
    clips = set(front.index[np.linalg.norm(pp - centre, axis=1) <= RADIUS_PX])

    rig = {}
    for cam_id, name in CAMERAS.items():
        i = intr.xs(name, level="camera_name")
        i = i[i.index.isin(clips)]
        e = extr.xs(name, level="sensor_name")
        e = e[e.index.isin(clips)]
        yaws = np.array([yaw_deg(r) for r in e.itertuples()])
        # median on the circle: around the mean direction (the rear tele camera points at +-180 deg)
        mean = np.degrees(np.arctan2(np.sin(np.radians(yaws)).mean(), np.cos(np.radians(yaws)).mean()))
        yaw = mean + np.median((yaws - mean + 180.0) % 360.0 - 180.0)
        rig[str(cam_id)] = {
            "name": name, "yaw_deg": round(float(yaw), 1),
            "cx": round(float(i.cx.median()), 1), "cy": round(float(i.cy.median()), 1),
            "bw_poly": [float(f"{i[f'bw_poly_{k}'].median():.6e}") for k in range(1, 5)],
        }
    out = {"source": "PhysicalAI-AV calibration (median over the clips of the most common rig)",
           "clips": len(clips), "share_of_clips": round(len(clips) / len(front), 2),
           "every_nth_chunk": args.every, "width": 1920, "height": 1080, "cameras": rig}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}: {len(clips)} clips ({out['share_of_clips']:.0%} of those read)")


if __name__ == "__main__":
    main()
