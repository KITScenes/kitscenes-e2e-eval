"""Run UniAD or DMAD (nuScenes checkpoints) on the KITScenes evaluation set.

The model code is the upstream checkout (models/UniAD with inference/uniad_dmad/uniad.patch, or models/DMAD);
the adaptations are in this folder: the dataset (kitscenes_dataset.py) and the test pipeline below. Writes
``<out-dir>/predictions.jsonl``: the planned trajectory, 6 points at 2 Hz (0.5 ... 3 s).
"""
import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODELS = {  # name -> (checkout folder name, model config inside it)
    'uniad': ('UniAD', 'projects/configs/stage2_e2e/base_e2e.py'),
    'dmad': ('DMAD', 'projects/configs/stage2_e2e/dmad_stage2.py'),
}
PREDICTION_HZ = 2.0
IMG_NORM = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
CLASS_NAMES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle', 'bicycle',
               'pedestrian', 'traffic_cone']
TEST_PIPELINE = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='WarpToNuScenesCameras'),
    dict(type='NormalizeMultiviewImage', **IMG_NORM),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='DefaultFormatBundle3D', class_names=CLASS_NAMES, with_label=False),
    dict(type='Collect3D', keys=['img', 'timestamp'],
         meta_keys=['box_type_3d', 'ego2global_translation', 'ego2global_rotation', 'lidar2img', 'can_bus',
                    'img_shape', 'l2g_r_mat', 'l2g_t', 'scene_token', 'cam_intrinsic', 'command', 'pts_filename',
                    'sample_idx']),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--model', choices=sorted(MODELS), required=True)
    p.add_argument('--model-dir', default=None, help='upstream checkout (default: models/<UniAD|DMAD>)')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--anchors', required=True, help='motion_anchor_infos_mode6.pkl')
    p.add_argument('--eval-set', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--root', default=None, help='dataset root (default: $KITSCENES_ROOT)')
    p.add_argument('--global-frame', default='rotated', choices=('rotated', 'keyframe'),
                   help="frame of the ego poses; 'keyframe' = the paper's runs (see kitscenes_dataset.py)")
    p.add_argument('--start', type=int, default=0, help='first keyframe index (for sharding)')
    p.add_argument('--end', type=int, default=None, help='end keyframe index, exclusive')
    return p.parse_args()


def set_anchor_path(node, path):
    """Point every `anchor_info_path` of the model config to *path* (the configs use a relative one)."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == 'anchor_info_path':
                node[key] = path
            else:
                set_anchor_path(value, path)
    elif isinstance(node, list):
        for value in node:
            set_anchor_path(value, path)


def planned_trajectory(result):
    """The planner output sdc_traj_all, (6, 2) in nuScenes lidar axes (x right, y forward)."""
    result = result[0] if isinstance(result, (list, tuple)) else result
    if 'sdc_traj_all' in result:
        traj = result['sdc_traj_all']
    else:
        traj = result['planning']['result_planning']['sdc_traj_all']
    return traj.detach().cpu().numpy().reshape(-1, 2)


def main():
    args = parse_args()
    folder, config = MODELS[args.model]
    model_dir = Path(args.model_dir or HERE.parents[1] / 'models' / folder).resolve()
    sys.path.insert(0, str(model_dir))
    sys.path.insert(0, str(HERE))

    import torch
    from mmcv import Config
    from mmcv.parallel import scatter
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataloader
    from mmdet3d.models import build_model
    import projects.mmdet3d_plugin  # noqa: F401  registers the model, its heads and pipeline steps
    from kitscenes_dataset import KITScenesE2E
    from kitscenes_e2e_eval.adapters import prediction_record, write_predictions

    if not torch.cuda.is_available():
        raise RuntimeError('UniAD / DMAD need a CUDA-enabled PyTorch')
    cfg = Config.fromfile(str(model_dir / config))
    set_anchor_path(cfg.model, str(Path(args.anchors).resolve()))
    dataset = KITScenesE2E(args.eval_set, root=args.root, global_frame=args.global_frame, pipeline=TEST_PIPELINE)
    records = dataset.eval_set['records']
    end = len(records) if args.end is None else min(args.end, len(records))
    keep = {r['id'] for r in records[args.start:end]}
    dataset.data_infos = [info for info in dataset.data_infos if info['record_id'] in keep]  # whole queues per keyframe
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.cuda().eval()

    by_id = {r['id']: r for r in records}
    rows = []
    for i, data in enumerate(loader):
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **scatter(data, [0])[0])
        info = dataset.data_infos[i]
        if info['is_keyframe']:
            traj = planned_trajectory(result)
            rows.append(prediction_record(by_id[info['record_id']], PREDICTION_HZ,
                                          [[p[1], -p[0]] for p in traj]))   # -> base frame: x forward, y left
        if (i + 1) % 60 == 0:
            print('{}/{} frames'.format(i + 1, len(dataset)), flush=True)
    write_predictions(Path(args.out_dir) / 'predictions.jsonl', rows)
    print('Wrote {} predictions to {}/predictions.jsonl'.format(len(rows), args.out_dir))


if __name__ == '__main__':
    main()
