"""The KITScenes evaluation set as input for the unmodified upstream UniAD / DMAD.

UniAD (https://github.com/OpenDriveLab/UniAD) and DMAD (https://github.com/shenyinzhe/DMAD) are trained on
nuScenes and read a queue of three frames per keyframe (1 s and 0.5 s before it, and the keyframe). For each
frame this dataset gives them:

- the six ring cameras, each resampled into the matching nuScenes camera (intrinsics and mounting rotation,
  1600x900) by :func:`kitscenes_e2e_eval.adapters.virtual_camera_warp` (pipeline step ``WarpToNuScenesCameras``);
- the ego state of the CAN bus (velocity, acceleration, yaw rate) from backward differences of the past poses;
- the driving command for the next 3 s, the window their training command is derived from.

The ego poses are handed over in the same frame as for SSR (inference/ssr/kitscenes_to_ssr.py, GLOBAL_FRAMES):
'rotated' (default) keeps every heading near 90 deg, away from the 0/360 wrap of the BEVFormer-style CAN bus;
'keyframe' reproduces the frame of the KITScenes paper's runs. Python >= 3.8; needs the model's code on sys.path.
"""
import math

import cv2
import mmcv
import numpy as np
from mmdet.datasets import DATASETS
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import Compose
from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes
from projects.mmdet3d_plugin.datasets.nuscenes_e2e_dataset import NuScenesE2EDataset
from pyquaternion import Quaternion

from kitscenes_e2e_eval.adapters import camera_calibration, command, dataset_root, image_path, past_poses, virtual_camera_warp
from kitscenes_e2e_eval.build_eval_set import load_eval_set
from kitscenes_e2e_eval.poses import matrix_to_quat_wxyz, rpy_to_matrix

# KITScenes short camera name -> nuScenes camera, and the nuScenes camera order of the UniAD/DMAD pipeline
CAMERAS = {
    'fv_m': 'CAM_FRONT', 'fv_l': 'CAM_FRONT_LEFT', 'fv_r': 'CAM_FRONT_RIGHT',
    'rv_m': 'CAM_BACK', 'rv_l': 'CAM_BACK_LEFT', 'rv_r': 'CAM_BACK_RIGHT',
}
PIPELINE_ORDER = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')

# The nuScenes cameras of the training data: (fx = fy, cx, cy) at 1600x900 and the camera -> ego rotation,
# each the median over the 10 logs of nuScenes v1.0-mini (the same targets as inference/ssr).
NUSCENES_SIZE = (1600, 900)
NUSCENES_CAMERAS = {
    'CAM_FRONT': ((1266.417, 816.267, 491.507),
                  [[+0.007493, -0.000001, +0.999972], [-0.999962, +0.004417, +0.007493], [-0.004417, -0.999990, +0.000032]]),
    'CAM_FRONT_LEFT': ((1272.598, 826.615, 479.752),
                       [[+0.821473, +0.002391, +0.570243], [-0.570240, +0.008503, +0.821434], [-0.002884, -0.999961, +0.008349]]),
    'CAM_FRONT_RIGHT': ((1260.847, 807.968, 495.334),
                        [[-0.837405, +0.006608, +0.546543], [-0.546457, +0.011317, -0.837411], [-0.011718, -0.999914, -0.005866]]),
    'CAM_BACK': ((809.221, 829.220, 481.778),
                 [[+0.005157, -0.012785, -0.999905], [+0.999985, +0.002138, +0.005130], [+0.002073, -0.999916, +0.012796]]),
    'CAM_BACK_LEFT': ((1256.741, 792.113, 492.776),
                      [[+0.947821, +0.001629, -0.318799], [+0.318801, -0.000871, +0.947821], [+0.001266, -0.999998, -0.001345]]),
    'CAM_BACK_RIGHT': ((1259.514, 807.253, 501.196),
                       [[-0.930481, +0.008568, -0.366240], [+0.366270, +0.002178, -0.930506], [-0.007175, -0.999961, -0.005164]]),
}
# UniAD / DMAD command index: 0 right, 1 left, 2 straight (lane changes and overtaking count as straight)
COMMANDS = {'turn right': 0, 'turn left': 1, 'u-turn': 1, 'drive straight on': 2, 'use right lane': 2,
            'use left lane': 2, 'use middle lane': 2, 'overtake': 2}
COMMAND_HORIZON = '3s'
QUEUE_OFFSETS = (-10, -5, 0)   # frames: 1 s and 0.5 s before the keyframe, the keyframe
DT = 0.1
GRAVITY = 9.807
GLOBAL_FRAMES = ('rotated', 'keyframe')
ROTATED_FRAME_YAW = math.pi / 2
# nuScenes lidar axes (x right, y forward, z up) -> base frame (x forward, y left, z up)
NUSCENES_LIDAR_TO_BASE = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def orthonormal(R):
    """Nearest rotation (SVD): pyquaternion rejects slightly non-orthonormal matrices."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def nuscenes_camera(camera):
    (focal, cx, cy), R = NUSCENES_CAMERAS[camera]
    return np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]]), orthonormal(R)


def to_global_frame(poses, global_frame):
    """Poses (x, y, z, roll, pitch, yaw) in the frame handed to the model (see GLOBAL_FRAMES)."""
    if global_frame == 'keyframe':
        return poses
    c, s = math.cos(ROTATED_FRAME_YAW), math.sin(ROTATED_FRAME_YAW)
    return {f: np.array([c * x - s * y, s * x + c * y, z, roll, pitch, yaw + ROTATED_FRAME_YAW])
            for f, (x, y, z, roll, pitch, yaw) in poses.items()}


def ego_quaternion(pose, global_frame):
    q = matrix_to_quat_wxyz(rpy_to_matrix(*pose[3:]))
    if global_frame == 'rotated' and q[0] < 0:
        q = -q
    return q.tolist()


def angle_difference(a, b):
    return (np.asarray(a) - np.asarray(b) + math.pi) % (2 * math.pi) - math.pi


def backward_kinematics(poses, frame):
    """Velocity and acceleration (xy, global frame) and angular rate at *frame*, from the frames before it."""
    velocity, acceleration, angular_rate = np.zeros(2), np.zeros(2), np.zeros(3)
    if frame - 1 in poses:
        velocity = (poses[frame][:2] - poses[frame - 1][:2]) / DT
        angular_rate = angle_difference(poses[frame][3:], poses[frame - 1][3:]) / DT
        if frame - 2 in poses:
            acceleration = (velocity - (poses[frame - 1][:2] - poses[frame - 2][:2]) / DT) / DT
    return velocity, acceleration, angular_rate


@DATASETS.register_module()
class KITScenesE2E(NuScenesE2EDataset):
    """Inference-only: the evaluation set as UniAD/DMAD samples, three per keyframe (the keyframe last)."""

    def __init__(self, eval_set, root=None, global_frame='rotated', pipeline=None, test_mode=True, **kwargs):
        if global_frame not in GLOBAL_FRAMES:
            raise ValueError('global_frame must be one of {}'.format(GLOBAL_FRAMES))
        # NuScenesE2EDataset.__init__ would load the nuScenes database: set what inference reads instead.
        self.eval_set = load_eval_set(eval_set)
        self.root = dataset_root(root)
        self.global_frame = global_frame
        self.test_mode = test_mode
        self.is_debug = False
        self.box_type_3d, self.box_mode_3d = LiDARInstance3DBoxes, Box3DMode.LIDAR
        self.filter_empty_gt = False
        self.pipeline = Compose(pipeline) if pipeline is not None else None
        self.queue_length = len(QUEUE_OFFSETS)
        for key, default in (('overlap_test', False), ('bev_size', (200, 200)), ('predict_steps', 12),
                             ('planning_steps', 6), ('past_steps', 4), ('fut_steps', 4), ('eval_mod', None)):
            setattr(self, key, kwargs.get(key, default))
        self.data_infos = [info for record in self.eval_set['records'] for info in self.keyframe_infos(record)]

    def keyframe_infos(self, record):
        kf = int(record['keyframe'])
        poses = to_global_frame(past_poses(record), self.global_frame)
        cams = {}
        for short, camera in CAMERAS.items():
            K_src, R_src, t = camera_calibration(record, short)
            K, R = nuscenes_camera(camera)
            cams[camera] = dict(short=short, K=K, R=R, t=t, src_from_dst=virtual_camera_warp(K_src, orthonormal(R_src), K, R))
        instruction = command(record, COMMAND_HORIZON)
        scene_token = '{}_{:010d}'.format(record['scene_id'], kf)
        infos = []
        for q, offset in enumerate(QUEUE_OFFSETS):
            frame = kf + offset if kf + offset in poses else kf
            pose = poses[frame]
            velocity, acceleration, angular_rate = backward_kinematics(poses, frame)
            rotation = ego_quaternion(pose, self.global_frame)
            yaw = pose[5]
            to_vehicle = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
            can_bus = np.zeros(18)
            can_bus[0:3] = [pose[0], pose[1], 0.]
            can_bus[3:7] = rotation
            can_bus[7:9] = to_vehicle @ acceleration
            can_bus[9] = GRAVITY
            can_bus[10:13] = angular_rate
            can_bus[13:15] = to_vehicle @ velocity
            patch_angle = (Quaternion(rotation).yaw_pitch_roll[0] / np.pi * 180.0) % 360.0
            can_bus[-2] = patch_angle / 180.0 * np.pi
            can_bus[-1] = patch_angle
            infos.append(dict(
                token='{}_{}'.format(scene_token, kf + offset), scene_token=scene_token, record_id=record['id'],
                timestamp=(frame - kf) * DT, can_bus=can_bus,
                ego2global_translation=[pose[0], pose[1], 0.], ego2global_rotation=rotation,
                images={c: str(image_path(self.root, self.eval_set, record, cams[c]['short'], frame)) for c in cams},
                cams=cams, command=COMMANDS[instruction], is_keyframe=offset == 0))
        return infos

    def get_data_info(self, index):
        info = self.data_infos[index]
        lidar2img, lidar2cam, intrinsics, warps, files = [], [], [], [], []
        for camera in PIPELINE_ORDER:
            c = info['cams'][camera]
            cam_to_base = np.eye(4)
            cam_to_base[:3, :3], cam_to_base[:3, 3] = c['R'], c['t']
            l2c = np.linalg.inv(cam_to_base) @ NUSCENES_LIDAR_TO_BASE
            viewpad = np.eye(4)
            viewpad[:3, :3] = c['K']
            lidar2img.append((viewpad @ l2c).astype(np.float32))
            lidar2cam.append(l2c.astype(np.float32))
            intrinsics.append(c['K'].astype(np.float32))
            warps.append(c['src_from_dst'])
            files.append(info['images'][camera])
        return dict(sample_idx=info['token'], pts_filename='dummy_lidar.pcd', sweeps=[], timestamp=info['timestamp'],
                    scene_token=info['scene_token'], can_bus=info['can_bus'],
                    ego2global_translation=info['ego2global_translation'],
                    ego2global_rotation=info['ego2global_rotation'],
                    img_filename=files, lidar2img=lidar2img, lidar2cam=lidar2cam, cam_intrinsic=intrinsics,
                    command=np.array(info['command']), src_from_dst=warps)

    def __getitem__(self, index):
        return self.prepare_test_data(index)

    def prepare_test_data(self, index):
        input_dict = self.get_data_info(index)
        self.pre_pipeline(input_dict)
        example = self.pipeline(input_dict)
        if 'img_metas' in example and not isinstance(example['img_metas'].data, list):
            example['img_metas'] = mmcv.parallel.DataContainer([example['img_metas'].data], cpu_only=True)
        return example

    def get_cat_ids(self, index):
        return []


@PIPELINES.register_module()
class WarpToNuScenesCameras(object):
    """Resample each view into its nuScenes camera with results['src_from_dst'] (black outside the source image)."""

    def __call__(self, results):
        imgs = [cv2.warpPerspective(img, np.asarray(warp, dtype=np.float64), NUSCENES_SIZE,
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                for img, warp in zip(results['img'], results['src_from_dst'])]
        results['img'] = imgs
        results['img_shape'] = results['ori_shape'] = results['pad_shape'] = [im.shape for im in imgs]
        return results
