"""Run the unmodified upstream SSR on the KITScenes evaluation set.

The adaptations live here, outside the SSR checkout: an image loader that resamples the KITScenes
cameras into the nuScenes cameras, a dataset class without nuScenes map labels, and a model class
that returns only the planned trajectory. Writes ``<out-dir>/predictions.jsonl`` (SSR's native
output: 6 points at 2 Hz, 0.5 s ... 3 s).
"""
import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SSR_ROOT = Path(os.environ.get('SSR_DIR', str(HERE.parents[1] / 'models' / 'SSR'))).resolve()
sys.path.insert(0, str(SSR_ROOT))
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402
import mmcv  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import DataContainer, MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint, wrap_fp16_model  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets.builder import DATASETS, PIPELINES  # noqa: E402
from mmdet.models import DETECTORS  # noqa: E402
from mmdet3d.apis import single_gpu_test  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

from kitscenes_e2e_eval.adapters import prediction_record, write_predictions  # noqa: E402
from kitscenes_e2e_eval.build_eval_set import load_eval_set  # noqa: E402
from kitscenes_to_ssr import GLOBAL_FRAMES, NUSCENES_SIZE, convert  # noqa: E402

SSR = import_module('projects.mmdet3d_plugin.SSR.SSR').SSR
build_dataloader = import_module('projects.mmdet3d_plugin.datasets.builder').build_dataloader
VADCustomNuScenesDataset = import_module('projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset').VADCustomNuScenesDataset

PREDICTION_HZ = 2.0


@PIPELINES.register_module()
class LoadKITScenesImages:
    """Load the six images and resample each into its nuScenes camera (1600x900)."""

    def __init__(self, to_float32=True):
        self.to_float32 = to_float32

    def __call__(self, results):
        images = []
        for filename, warp in zip(results['img_filename'], results['img_warps']):
            image = mmcv.imread(filename, 'unchanged')
            if image is None:
                raise FileNotFoundError(filename)
            images.append(cv2.warpPerspective(image, warp, NUSCENES_SIZE,
                                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                              borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        stacked = np.stack(images, axis=-1)
        if self.to_float32:
            stacked = stacked.astype(np.float32)
        results.update(
            filename=results['img_filename'],
            img=[stacked[..., i] for i in range(stacked.shape[-1])],
            img_shape=stacked.shape, ori_shape=stacked.shape, pad_shape=stacked.shape, scale_factor=1.,
            img_norm_cfg=dict(mean=np.zeros(3, dtype=np.float32), std=np.ones(3, dtype=np.float32), to_rgb=False),
        )
        return results


@PIPELINES.register_module()
class PrepareKITScenesLabels:
    def __call__(self, results):
        results['gt_attr_labels'] = results['attr_labels']
        return results


@DATASETS.register_module()
class KITScenesDataset(VADCustomNuScenesDataset):
    def get_data_info(self, index):
        input_dict = super().get_data_info(index)
        # same camera order as img_filename, which VAD builds from info['cams']
        input_dict['img_warps'] = [camera['src_from_dst'] for camera in self.data_infos[index]['cams'].values()]
        return input_dict

    def vectormap_pipeline(self, example, input_dict):
        example['map_gt_labels_3d'] = DataContainer(torch.empty(0, dtype=torch.long))
        example['map_gt_bboxes_3d'] = DataContainer([], cpu_only=True)
        return example


@DETECTORS.register_module()
class KITScenesSSR(SSR):
    """Upstream inference and temporal state, without the nuScenes label evaluation."""

    def simple_test(self, img_metas, img=None, prev_bev=None, ego_his_trajs=None,
                    ego_fut_cmd=None, ego_lcf_feat=None, **kwargs):
        features = self.extract_feat(img=img, img_metas=img_metas)
        outputs = self.pts_bbox_head(features, img_metas, prev_bev=prev_bev, cmd=ego_fut_cmd,
                                     ego_his_trajs=ego_his_trajs, ego_lcf_feat=ego_lcf_feat)
        results = [dict(pts_bbox=dict(ego_fut_preds=p.cpu(), ego_fut_cmd=ego_fut_cmd.cpu()))
                   for p in outputs['ego_fut_preds']]
        return outputs['bev_embed'], results


def build_config(data_root, annotations):
    config = Config.fromfile(str(SSR_ROOT / 'projects/configs/SSR/SSR_e2e.py'))
    config.model.type = 'KITScenesSSR'
    config.model.pretrained = None
    config.model.train_cfg = None
    config.data.test.update(type='KITScenesDataset', data_root=str(data_root), ann_file=str(annotations),
                            test_mode=True)
    config.data.test.pop('samples_per_gpu', None)
    config.data.test.pipeline = [
        dict(type='PrepareKITScenesLabels') if step['type'] == 'CustomObjectRangeFilter' else step
        for step in config.data.test.pipeline if step['type'] != 'CustomObjectNameFilter'
    ]
    config.data.test.pipeline[0] = dict(type='LoadKITScenesImages', to_float32=True)
    return config


def export_predictions(eval_set, dataset, outputs, path):
    if len(dataset.data_infos) != len(outputs):
        raise ValueError('inference result count does not match the converted dataset')
    records = {r['id']: r for r in eval_set['records']}
    rows = []
    for info, result in zip(dataset.data_infos, outputs):
        if not info['is_keyframe']:
            continue
        prediction = result['pts_bbox']
        mode = int(prediction['ego_fut_cmd'].reshape(-1).argmax())   # the trajectory of the given command
        trajectory = prediction['ego_fut_preds'][mode].cumsum(0)     # SSR lidar frame: x right, y forward
        rows.append(prediction_record(records[info['record_id']], PREDICTION_HZ,
                                      [[float(p[1]), float(-p[0])] for p in trajectory]))
    if len(rows) != len(records):
        raise ValueError('{} predictions for {} keyframes'.format(len(rows), len(records)))
    write_predictions(path, rows)
    print('Wrote {} predictions to {}'.format(len(rows), path))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--eval-set', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--num-past-frames', type=int, default=2,
                        help='0: non-temporal; 2: temporal (frames 1 s and 0.5 s before the keyframe)')
    parser.add_argument('--root', default=None, help='dataset root (default: $KITSCENES_ROOT)')
    parser.add_argument('--global-frame', choices=GLOBAL_FRAMES, default='rotated',
                        help="frame of SSR's ego poses; 'keyframe' = the paper's runs (see kitscenes_to_ssr.py)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('SSR needs a CUDA-enabled PyTorch')
    out_dir = Path(args.out_dir).resolve()
    work = out_dir / 'work'
    annotations = convert(args.eval_set, work, args.num_past_frames, args.root, args.global_frame)
    config = build_config(work, annotations)
    set_random_seed(0)
    dataset = build_dataset(config.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False,
                              nonshuffler_sampler=config.data.nonshuffler_sampler)
    model = build_model(config.model, test_cfg=config.get('test_cfg'))
    if config.get('fp16') is not None:
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    model = MMDataParallel(model, device_ids=[0])
    outputs = single_gpu_test(model, loader)
    export_predictions(load_eval_set(args.eval_set), dataset, outputs, out_dir / 'predictions.jsonl')


if __name__ == '__main__':
    main()
