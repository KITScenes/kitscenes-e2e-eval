"""The KITScenes evaluation set as input for the NAVSIM planners (TransFuser, LTF, DiffusionDrive).

All three consume one frame through NAVSIM's ``TransfuserFeatureBuilder``, which this adapter feeds unchanged
with a NAVSIM ``AgentInput``:

- **Cameras:** the three front ring cameras, read through the kitscenes API (``Frame.image``), are resampled
  into NAVSIM's (nuPlan's) CAM_L0, CAM_F0 and CAM_R0 (intrinsics and mounting rotation, 1920x1080) by
  :func:`kitscenes_e2e_eval.adapters.virtual_camera_warp`; the feature builder then stitches and crops them as
  in training.
- **Lidar:** the top lidar sweep at the keyframe, motion-compensated by the kitscenes API, in the base frame
  raised so that the road lies at NAVSIM's ground height. Returns from the ego vehicle's own body are removed
  (NAVSIM's point clouds have none).
- **Ego state:** velocity and acceleration from a quadratic fit to the positions of the last 0.5 s (past
  poses only), and the driving command for the next 5 s (NAVSIM's command is route-based and looks further
  ahead than nuScenes' 3 s).

Only ``navsim.common.dataclasses`` is imported from NAVSIM; it is the same in NAVSIM and in DiffusionDrive's
fork of it.
"""
from typing import Dict

import cv2
import numpy as np

from navsim.common.dataclasses import AgentInput, Camera, Cameras, EgoStatus, Lidar

from kitscenes_e2e_eval.adapters import (camera_calibration, camera_name, command, dataset_root, past_poses,
                                         virtual_camera_warp)
from kitscenes_e2e_eval.build_eval_set import load_eval_set

# NAVSIM cameras: intrinsics (the same in all logs) and camera -> ego rotations (per-log medians).
NAVSIM_SIZE = (1920, 1080)
NAVSIM_K = np.array([[1545.0, 0.0, 960.0], [0.0, 1545.0, 560.0], [0.0, 0.0, 1.0]])
NAVSIM_ROTATION = {
    'cam_l0': [[0.820892, 0.005925, 0.571053], [-0.570916, -0.015693, 0.820858], [0.013825, -0.999859, -0.009500]],
    'cam_f0': [[0.003096, -0.025271, 0.999676], [-0.999957, -0.008835, 0.002873], [0.008759, -0.999642, -0.025297]],
    'cam_r0': [[-0.823618, 0.013166, 0.566993], [-0.567034, 0.000689, -0.823694], [-0.011235, -0.999913, 0.006898]],
}
SOURCE_CAMERA = {'cam_l0': 'fv_l', 'cam_f0': 'fv_m', 'cam_r0': 'fv_r'}
NAVSIM_GROUND_Z = -0.30            # road height in NAVSIM's ego frame
# The ego vehicle's footprint in the base frame: the top lidar sees the car's own body there.
EGO_FOOTPRINT_X = (-2.35, 2.55)
EGO_FOOTPRINT_Y = (-1.00, 1.00)
# NAVSIM's one-hot command [left, straight, right, unknown]; lane changes and overtaking count as straight,
# a u-turn as left (as for the nuScenes models).
COMMANDS = {'turn left': 0, 'u-turn': 0, 'drive straight on': 1, 'use right lane': 1, 'use left lane': 1,
            'use middle lane': 1, 'overtake': 1, 'turn right': 2}
COMMAND_HORIZON = '5s'
EGO_FIT_FRAMES = 5                 # quadratic fit over the keyframe and the 5 frames before it (0.5 s)
HZ = 10.0


def orthonormal(R):
    """Nearest rotation (SVD); the rotations above are rounded to 6 decimals."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


NAVSIM_ROTATION = {name: orthonormal(R) for name, R in NAVSIM_ROTATION.items()}


def ego_velocity_acceleration(record):
    """Velocity and acceleration (x, y) at the keyframe from a quadratic fit to the last 0.5 s of positions."""
    poses = past_poses(record)
    keyframe = int(record['keyframe'])
    xy = np.array([poses[keyframe - k][:2] for k in range(EGO_FIT_FRAMES, -1, -1)])
    t = np.arange(-EGO_FIT_FRAMES, 1) / HZ
    a2, a1, _ = np.polyfit(t, xy, 2)
    return a1.astype(np.float32), (2.0 * a2).astype(np.float32)


def driving_command(record):
    one_hot = np.zeros(4, dtype=np.int64)
    one_hot[COMMANDS[command(record, COMMAND_HORIZON)]] = 1
    return one_hot


def on_ego(xyz):
    return ((xyz[:, 0] > EGO_FOOTPRINT_X[0]) & (xyz[:, 0] < EGO_FOOTPRINT_X[1])
            & (xyz[:, 1] > EGO_FOOTPRINT_Y[0]) & (xyz[:, 1] < EGO_FOOTPRINT_Y[1]))


class KITScenesNavsim:
    """``AgentInput`` per keyframe of the evaluation set."""

    def __init__(self, eval_set_path, root=None):
        import kitscenes  # lidar and camera images are read through the kitscenes API (pip install ".[build]")

        self.eval_set = load_eval_set(eval_set_path)
        self.records = self.eval_set['records']
        self.root = dataset_root(root)
        # deskew with the same orientation source as the evaluation set's poses
        use_imu = self.eval_set['meta']['orientation'] == 'imu_refined'
        splits = sorted({r['split'] for r in self.records})
        self.dataset = kitscenes.open(self.root, splits=splits, use_imu=use_imu)
        print('KITScenes for NAVSIM: {} keyframes, 3 front cameras into NAVSIM L0/F0/R0, lidar deskewed '
              '(use_imu={}), command {}'.format(len(self.records), use_imu, COMMAND_HORIZON))

    def __len__(self):
        return len(self.records)

    def cameras(self, record, z_offset, frame):
        """The three front cameras of the kitscenes ``frame`` (the keyframe), warped into NAVSIM's cameras."""
        cams: Dict[str, Camera] = {}
        for name, short in SOURCE_CAMERA.items():
            K, R, t = camera_calibration(record, short)
            rgb = frame.image(camera_name(self.eval_set, short))   # kitscenes API: decoded RGB, image corrections applied
            image = cv2.warpPerspective(rgb,
                                        virtual_camera_warp(K, R, NAVSIM_K, NAVSIM_ROTATION[name]), NAVSIM_SIZE,
                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # the camera pose lives in the same raised frame as the lidar points
            cams[name] = Camera(image=image, sensor2lidar_rotation=NAVSIM_ROTATION[name],
                                sensor2lidar_translation=t + np.array([0.0, 0.0, z_offset]), intrinsics=NAVSIM_K)
        empty = Camera()
        return Cameras(cam_f0=cams['cam_f0'], cam_l0=cams['cam_l0'], cam_r0=cams['cam_r0'],
                       cam_l1=empty, cam_l2=empty, cam_r1=empty, cam_r2=empty, cam_b0=empty)

    def lidar(self, frame, z_offset):
        """(6, N) points for NAVSIM: x, y, z (raised), reflectivity, ring, lidar id."""
        raw = frame.lidar('lidar_top', deskew=False)
        cloud = frame.lidar('lidar_top', deskew=True)   # same points, same order
        keep = ~on_ego(raw.xyz)                         # selected before deskewing, which moves them off the car
        xyz = cloud.xyz[keep].astype(np.float64)
        xyz[:, 2] += z_offset
        points = np.zeros((6, len(xyz)), dtype=np.float32)
        points[0:3] = xyz.T
        points[3] = cloud.attrs['reflectivity'][keep]
        points[4] = cloud.attrs['ring'][keep]
        return points

    def agent_input(self, index, sensors=True):
        """NAVSIM's AgentInput for one keyframe; with sensors=False only the ego state (EgoStatusMLP)."""
        record = self.records[index]
        scene = self.dataset.scene(record['scene_id'])
        z_offset = NAVSIM_GROUND_Z + scene.road_height_m   # base origin above the road -> NAVSIM's ego frame
        velocity, acceleration = ego_velocity_acceleration(record)
        ego = EgoStatus(ego_pose=np.zeros(3, dtype=np.float32), ego_velocity=velocity,
                        ego_acceleration=acceleration, driving_command=driving_command(record))
        if not sensors:
            return AgentInput(ego_statuses=[ego], cameras=[], lidars=[])
        frame = scene[int(record['keyframe'])]
        lidar = Lidar(self.lidar(frame, z_offset))
        return AgentInput(ego_statuses=[ego], cameras=[self.cameras(record, z_offset, frame)], lidars=[lidar])
