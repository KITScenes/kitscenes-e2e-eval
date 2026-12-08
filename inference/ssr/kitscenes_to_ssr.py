"""Turn the KITScenes evaluation set into info files for the unmodified upstream SSR.

SSR (https://github.com/PeidongLi/SSR) is trained on nuScenes and reads nuScenes-style info
records (VAD format). For every keyframe this writes one record per input frame (the keyframe and,
for the temporal variant, the frames 0.5 s and 1 s before it) with:

- the six ring cameras, each resampled into the matching nuScenes camera (intrinsics and mounting
  rotation, 1600x900) by :func:`kitscenes_e2e_eval.adapters.virtual_camera_warp`;
- the ego state SSR reads from the CAN bus (velocity, acceleration, yaw rate), from the past poses;
- empty future labels: only the keyframe and the frames before it are used;
- the driving command of the next 3 s, the window SSR was trained with.

Python >= 3.8, numpy only (runs in the SSR environment).
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np

from kitscenes_e2e_eval.adapters import (camera_calibration, command, dataset_root, image_path, past_poses,
                                         virtual_camera_warp)
from kitscenes_e2e_eval.build_eval_set import load_eval_set
from kitscenes_e2e_eval.poses import matrix_to_quat_wxyz, rpy_to_matrix

# KITScenes short camera name -> nuScenes camera
CAMERAS = {
    'fv_m': 'CAM_FRONT', 'fv_l': 'CAM_FRONT_LEFT', 'fv_r': 'CAM_FRONT_RIGHT',
    'rv_m': 'CAM_BACK', 'rv_l': 'CAM_BACK_LEFT', 'rv_r': 'CAM_BACK_RIGHT',
}
EGO_TO_LIDAR = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

# The nuScenes cameras SSR was trained on: (fx = fy, cx, cy) at 1600x900 and the camera -> ego
# rotation, each the median over the 10 logs of nuScenes v1.0-mini (calibrated_sensor.json).
NUSCENES_SIZE = (1600, 900)
NUSCENES_CAMERAS = {
    'CAM_FRONT': ((1266.417, 816.267, 491.507),
                  [[+0.007493, -0.000001, +0.999972],
                   [-0.999962, +0.004417, +0.007493],
                   [-0.004417, -0.999990, +0.000032]]),
    'CAM_FRONT_LEFT': ((1272.598, 826.615, 479.752),
                       [[+0.821473, +0.002391, +0.570243],
                        [-0.570240, +0.008503, +0.821434],
                        [-0.002884, -0.999961, +0.008349]]),
    'CAM_FRONT_RIGHT': ((1260.847, 807.968, 495.334),
                        [[-0.837405, +0.006608, +0.546543],
                         [-0.546457, +0.011317, -0.837411],
                         [-0.011718, -0.999914, -0.005866]]),
    'CAM_BACK': ((809.221, 829.220, 481.778),
                 [[+0.005157, -0.012785, -0.999905],
                  [+0.999985, +0.002138, +0.005130],
                  [+0.002073, -0.999916, +0.012796]]),
    'CAM_BACK_LEFT': ((1256.741, 792.113, 492.776),
                      [[+0.947821, +0.001629, -0.318799],
                       [+0.318801, -0.000871, +0.947821],
                       [+0.001266, -0.999998, -0.001345]]),
    'CAM_BACK_RIGHT': ((1259.514, 807.253, 501.196),
                       [[-0.930481, +0.008568, -0.366240],
                        [+0.366270, +0.002178, -0.930506],
                        [-0.007175, -0.999961, -0.005164]]),
}

# SSR's one-hot command (VAD convention): right, left, straight. Lane changes and overtaking count
# as straight, a u-turn as left.
COMMANDS = {
    'turn right': [1, 0, 0], 'turn left': [0, 1, 0], 'u-turn': [0, 1, 0],
    'drive straight on': [0, 0, 1], 'use right lane': [0, 0, 1], 'use left lane': [0, 0, 1],
    'use middle lane': [0, 0, 1], 'overtake': [0, 0, 1],
}
# SSR derives its training command from where the vehicle is 3 s ahead (6 steps at 2 Hz).
COMMAND_HORIZON = '3s'
PAST_STEP = 5  # frames between SSR's input frames: 0.5 s at 10 Hz
HZ = 10.0
DT = 0.1      # s between frames

# The "global" frame SSR sees (ego2global poses, CAN bus). SSR (from BEVFormer / VAD) feeds the heading as an
# angle in [0, 360) deg and its frame-to-frame difference, and the raw ego quaternion, into the network. In the
# keyframe frame the heading is ~0 deg, right at the 0/360 wrap: a tiny negative heading becomes ~360 deg, and the
# network sees a heading change of ~360 deg instead of ~0 deg, depending on the sign of a rounding error. The
# default 'rotated' frame is the keyframe frame turned by 90 deg about the vertical axis (positions and
# orientations rigidly), so every heading SSR sees is near 90 deg, far from the wrap, and the quaternion is
# written with qw >= 0 (qw ~ 0.71, so its sign is stable). 'keyframe' reproduces the frame of the paper's runs.
GLOBAL_FRAMES = ('rotated', 'keyframe')
ROTATED_FRAME_YAW = math.pi / 2


def nuscenes_intrinsic(camera):
    (focal, cx, cy), _ = NUSCENES_CAMERAS[camera]
    return np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])


def camera_infos(record):
    """Per nuScenes camera: the virtual camera SSR sees and the warp from it into the KITScenes image."""
    out = {}
    for short, camera in CAMERAS.items():
        K_src, R_src, t = camera_calibration(record, short)
        K = nuscenes_intrinsic(camera)
        R = np.array(NUSCENES_CAMERAS[camera][1], dtype=np.float64)
        out[camera] = dict(
            cam_intrinsic=K,
            sensor2ego_rotation=matrix_to_quat_wxyz(R).tolist(),
            sensor2ego_translation=t.tolist(),
            sensor2lidar_rotation=EGO_TO_LIDAR @ R,
            sensor2lidar_translation=EGO_TO_LIDAR @ t,
            src_from_dst=virtual_camera_warp(K_src, R_src, K, R),
        )
    return out


def to_global_frame(poses, global_frame):
    """Poses (x, y, z, roll, pitch, yaw) in the frame handed to SSR (see GLOBAL_FRAMES)."""
    if global_frame == 'keyframe':
        return poses
    c, s = math.cos(ROTATED_FRAME_YAW), math.sin(ROTATED_FRAME_YAW)
    out = {}
    for frame, (x, y, z, roll, pitch, yaw) in poses.items():
        # Rz(a) @ Rz(yaw) Ry(pitch) Rx(roll) = Rz(yaw + a) Ry(pitch) Rx(roll)
        out[frame] = np.array([c * x - s * y, s * x + c * y, z, roll, pitch, yaw + ROTATED_FRAME_YAW])
    return out


def ego_quaternion(pose, global_frame):
    """ego -> global rotation as (qw, qx, qy, qz); with qw >= 0 in the rotated frame."""
    q = matrix_to_quat_wxyz(rpy_to_matrix(*pose[3:]))
    if global_frame == 'rotated' and q[0] < 0:
        q = -q
    return q.tolist()


def angle_difference(a, b):
    """a - b for angles, wrapped to [-pi, pi) (no jump when the yaw crosses +-180 deg)."""
    return (np.asarray(a) - np.asarray(b) + math.pi) % (2 * math.pi) - math.pi


def can_bus(poses, frame):
    """SSR's 18-value CAN-bus vector: position, acceleration and velocity in the vehicle frame, yaw rate."""
    pose = poses[frame]
    velocity, acceleration, angular_rate = np.zeros(2), np.zeros(2), np.zeros(3)
    if frame - 1 in poses:
        velocity = (pose[:2] - poses[frame - 1][:2]) / DT
        angular_rate = angle_difference(pose[3:], poses[frame - 1][3:]) / DT
        if frame - 2 in poses:
            acceleration = (velocity - (poses[frame - 1][:2] - poses[frame - 2][:2]) / DT) / DT
    elif frame + 1 in poses:
        velocity = (poses[frame + 1][:2] - pose[:2]) / DT
        angular_rate = angle_difference(poses[frame + 1][3:], pose[3:]) / DT
        if frame + 2 in poses:
            acceleration = ((poses[frame + 2][:2] - poses[frame + 1][:2]) / DT - velocity) / DT
    yaw = pose[5]
    to_vehicle = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    out = np.zeros(18, dtype=np.float64)
    out[:3] = [pose[0], pose[1], 0.]
    out[7:9] = to_vehicle @ acceleration
    out[9] = 9.807
    out[10:13] = angular_rate
    out[13:15] = to_vehicle @ velocity
    return out


def keyframe_infos(eval_set, record, index, num_past_frames, root, dummy_lidar, global_frame='rotated'):
    """SSR info records of one keyframe: the input frames, oldest first, the keyframe last."""
    kf = int(record['keyframe'])
    poses = to_global_frame(past_poses(record), global_frame)
    frames = [kf - step * PAST_STEP for step in range(num_past_frames, -1, -1) if kf - step * PAST_STEP in poses]
    instruction = command(record, COMMAND_HORIZON)
    cmd = np.array(COMMANDS[instruction], dtype=np.float32)
    cams = camera_infos(record)
    token = '{}_{}'.format(record['scene_id'], kf)
    infos = []
    for q, frame in enumerate(frames):
        pose = poses[frame]
        position = [pose[0], pose[1], 0.]
        rotation = ego_quaternion(pose, global_frame)
        timestamp = (index + 1) * 10_000_000_000 + int((frame - kf) / HZ * 1e6)
        cameras = {camera: dict(info, data_path=str(image_path(root, eval_set, record, short, frame)), type=camera,
                                ego2global_translation=position, ego2global_rotation=rotation, timestamp=timestamp)
                   for short, camera in CAMERAS.items() for info in [cams[camera]]}
        infos.append(dict(
            lidar_path=str(dummy_lidar),
            token='{}_{:02d}'.format(token, q),
            prev='{}_{:02d}'.format(token, q - 1) if q else '',
            next='{}_{:02d}'.format(token, q + 1) if q < len(frames) - 1 else '',
            can_bus=can_bus(poses, frame),
            frame_idx=q,
            sweeps=[],
            cams=cameras,
            scene_token='kitscenes_{}'.format(token),
            lidar2ego_translation=[0., 0., 0.],
            lidar2ego_rotation=[0.7071067811865476, 0., 0., -0.7071067811865476],
            ego2global_translation=position,
            ego2global_rotation=rotation,
            timestamp=timestamp,
            # SSR's label slots for the future (used upstream only for its nuScenes metrics) stay empty:
            # the adapter never reads the reference future.
            fut_valid_flag=False,
            map_location='boston-seaport',
            gt_boxes=np.zeros((0, 7), dtype=np.float32),
            gt_names=np.array([], dtype=str),
            gt_velocity=np.zeros((0, 2), dtype=np.float32),
            num_lidar_pts=np.array([], dtype=np.int32),
            num_radar_pts=np.array([], dtype=np.int32),
            valid_flag=np.array([], dtype=bool),
            gt_agent_fut_trajs=np.zeros((0, 12), dtype=np.float32),
            gt_agent_fut_masks=np.zeros((0, 6), dtype=np.float32),
            gt_agent_lcf_feat=np.zeros((0, 9), dtype=np.float32),
            gt_agent_fut_yaw=np.zeros((0, 6), dtype=np.float32),
            gt_agent_fut_goal=np.zeros(0, dtype=np.float32),
            gt_ego_his_trajs=np.zeros((2, 2), dtype=np.float32),
            gt_ego_fut_trajs=np.zeros((6, 2), dtype=np.float32),
            gt_ego_fut_masks=np.zeros(6, dtype=np.float32),
            gt_ego_fut_cmd=cmd,
            gt_ego_lcf_feat=np.zeros(9, dtype=np.float32),
            driving_instruction=instruction,
            record_id=record['id'],
            is_keyframe=q == len(frames) - 1,
        ))
    return infos


def write_dummy_files(directory):
    """The files SSR's nuScenes dataset class opens although nothing of them is used: an empty lidar
    sweep and empty map-expansion files."""
    directory = Path(directory)
    (directory / 'maps' / 'expansion').mkdir(parents=True, exist_ok=True)
    lidar = directory / 'dummy_lidar.bin'
    np.zeros(5, dtype=np.float32).tofile(str(lidar))
    layers = ['polygon', 'line', 'node', 'drivable_area', 'road_segment', 'road_block', 'lane', 'ped_crossing',
              'walkway', 'stop_line', 'carpark_area', 'road_divider', 'lane_divider', 'traffic_light',
              'lane_connector']
    empty_map = dict({'version': '1.3', 'canvas_edge': [10000, 10000]}, **{k: [] for k in layers},
                     arcline_path_3={}, connectivity={})
    for location in ('boston-seaport', 'singapore-hollandvillage', 'singapore-onenorth', 'singapore-queenstown'):
        with open(str(directory / 'maps' / 'expansion' / '{}.json'.format(location)), 'w') as f:
            json.dump(empty_map, f)
    return lidar


def convert(eval_set_path, out_dir, num_past_frames, root=None, global_frame='rotated'):
    """Write ``<out_dir>/kitscenes_infos_past<N>.pkl`` and the dummy files; returns the pickle path."""
    if num_past_frames < 0:
        raise ValueError('num_past_frames must be nonnegative')
    if global_frame not in GLOBAL_FRAMES:
        raise ValueError('global_frame must be one of {}'.format(GLOBAL_FRAMES))
    eval_set = load_eval_set(eval_set_path)
    root = dataset_root(root)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy_lidar = write_dummy_files(out_dir)
    infos = []
    for index, record in enumerate(eval_set['records']):
        infos.extend(keyframe_infos(eval_set, record, index, num_past_frames, root, dummy_lidar, global_frame))
    path = out_dir / 'kitscenes_infos_past{}.pkl'.format(num_past_frames)
    with open(str(path), 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': {'version': 'kitscenes-e2e-1.0'}}, f)
    print('Wrote {} frames of {} keyframes to {}'.format(len(infos), len(eval_set['records']), path))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--eval-set', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--num-past-frames', type=int, default=2)
    parser.add_argument('--root', default=None, help='dataset root (default: $KITSCENES_ROOT)')
    parser.add_argument('--global-frame', choices=GLOBAL_FRAMES, default='rotated',
                        help="frame of SSR's ego poses; 'keyframe' = the paper's runs (see GLOBAL_FRAMES)")
    args = parser.parse_args()
    convert(args.eval_set, args.out_dir, args.num_past_frames, args.root, args.global_frame)


if __name__ == '__main__':
    main()
