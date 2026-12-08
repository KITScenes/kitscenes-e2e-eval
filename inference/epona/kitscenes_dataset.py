"""The KITScenes evaluation set as input for Epona (nuPlan model).

Epona (https://github.com/Kevin-thu/Epona) conditions on the front camera and the ego poses of the
past frames at 5 Hz. Per keyframe this returns the past frames at 5 Hz (every second 10 Hz frame up
to the keyframe): the front ring camera resampled into nuPlan's CAM_F0 (intrinsics and mounting
rotation, 1920x1080) by :func:`kitscenes_e2e_eval.adapters.virtual_camera_warp` and resized to the
training resolution as in Epona's nuPlan training, and the 4x4 poses in the base frame at the keyframe.
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from kitscenes_e2e_eval.adapters import camera_calibration, dataset_root, image_path, past_matrices, virtual_camera_warp
from kitscenes_e2e_eval.build_eval_set import load_eval_set

# nuPlan CAM_F0 at 1920x1080 and its camera -> ego rotation (per-log median, ~1.45 deg pitched down);
# NAVSIM, built on nuPlan, uses the same camera.
NUPLAN_SIZE = (1920, 1080)
NUPLAN_K = np.array([[1545.0, 0.0, 960.0], [0.0, 1545.0, 560.0], [0.0, 0.0, 1.0]])
NUPLAN_R_F0 = np.array([[0.003096, -0.025271, 0.999676],
                        [-0.999957, -0.008835, 0.002873],
                        [0.008759, -0.999642, -0.025297]])
CAMERA = 'fv_m'      # front ring camera
SOURCE_HZ = 10


class KITScenesEpona(Dataset):
    def __init__(self, eval_set_path, downsample_fps=5, h=512, w=1024, root=None):
        self.eval_set = load_eval_set(eval_set_path)
        self.records = self.eval_set['records']
        self.root = dataset_root(root)
        self.step = SOURCE_HZ // downsample_fps
        self.h, self.w = h, w
        print('KITScenes for Epona: {} keyframes, {} Hz -> {} Hz, front camera into nuPlan CAM_F0, {}x{}'.format(
            len(self.records), SOURCE_HZ, downsample_fps, w, h))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        K, R, _ = camera_calibration(record, CAMERA)
        warp = virtual_camera_warp(K, R, NUPLAN_K, NUPLAN_R_F0)
        poses = past_matrices(record)
        frames = sorted(poses)[::self.step]   # keyframe - 40, - 38, ..., keyframe
        images, matrices = [], []
        for frame in frames:
            image = np.asarray(Image.open(image_path(self.root, self.eval_set, record, CAMERA, frame)))
            image = Image.fromarray(cv2.warpPerspective(image, warp, NUPLAN_SIZE,
                                                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0))
            image = image.resize((self.w, self.h), Image.BICUBIC)
            images.append(torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float())
            matrices.append(torch.from_numpy(poses[frame]))
        images = (torch.stack(images, 0) / 255.0 - 0.5) * 2   # [-1, 1]
        return images, torch.stack(matrices, 0).float()
