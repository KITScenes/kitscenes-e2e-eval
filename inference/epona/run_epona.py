"""Run the unmodified upstream Epona (nuPlan checkpoint) on the KITScenes evaluation set.

The rollout follows Epona's own test scripts (scripts/test/test_nuplan.py and test_free.py, MIT
licence, Copyright (c) 2024 FoundationVision): the model is conditioned on the last
`condition_frames` past frames (front camera + poses at 5 Hz) and then rolls out on its own
predictions (self_pred_traj=True). Two trajectories per keyframe, each written to
``<out-dir>/<variant>/predictions.jsonl`` (5 Hz):

- single_step: the full trajectory TrajDiT predicts from the GT condition window (traj_len points);
- autoreg: the first step of every rollout step, chained (test_video_frames points).
"""
import argparse
import math
import os
import random
import runpy
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPONA_ROOT = Path(os.environ.get('EPONA_DIR', str(HERE.parents[1] / 'models' / 'Epona'))).resolve()
sys.path.insert(0, str(EPONA_ROOT))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from einops import rearrange  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from models.model import TrainTransformersDiT  # noqa: E402
from models.modules.tokenizer import VAETokenizer  # noqa: E402
from utils.preprocess import get_rel_pose  # noqa: E402

from kitscenes_dataset import KITScenesEpona  # noqa: E402
from kitscenes_e2e_eval.adapters import prediction_record, write_predictions  # noqa: E402

SEED = 1234
VARIANTS = ('single_step', 'autoreg')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def keyframe_seed(record_id):
    """Seed of one keyframe: fixed per keyframe id, so a result does not depend on the order or the sharding.

    Note: the Epona results of the KITScenes paper were made with the seed set once per run (SEED, in shards),
    so a keyframe's random sample depended on the keyframes before it. The method is unchanged, but rerun
    trajectories differ per keyframe and the averages within the sampling noise (inference/epona/README.md).
    """
    return (SEED + zlib.crc32(record_id.encode())) % 2 ** 32


def accumulate_future_traj(deltas):
    """Chain local (forward, left, yaw in degrees) steps into positions; returns (N, 2) without the origin."""
    positions = np.zeros((len(deltas) + 1, 2), dtype=np.float32)
    yaw_deg = 0.0
    for i, (forward, left, dyaw) in enumerate(deltas[:, :3]):
        a = math.radians(yaw_deg)
        positions[i + 1, 0] = positions[i, 0] + float(forward) * math.cos(a) - float(left) * math.sin(a)
        positions[i + 1, 1] = positions[i, 1] + float(forward) * math.sin(a) + float(left) * math.cos(a)
        yaw_deg += float(dyaw)
    return positions[1:]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--eval-set', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--checkpoint', required=True, help='epona_nuplan.pkl')
    parser.add_argument('--vae-checkpoint', required=True, help='dcae_td_20000.pkl')
    parser.add_argument('--num-sampling-steps', type=int, default=None, help='diffusion steps (default: config)')
    parser.add_argument('--test-video-frames', type=int, default=15, help='autoregressive rollout length')
    parser.add_argument('--start', type=int, default=0, help='first keyframe index (for sharding)')
    parser.add_argument('--end', type=int, default=None, help='end keyframe index, exclusive')
    parser.add_argument('--root', default=None, help='dataset root (default: $KITSCENES_ROOT)')
    parser.add_argument('--config', default=str(EPONA_ROOT / 'configs/dit_config_dcae_nuplan.py'))
    args = parser.parse_args()
    # The nuPlan training config (image size, condition frames, trajectory length, ...) plus our arguments,
    # under the names Epona's model code reads.
    cfg = argparse.Namespace(**{k: v for k, v in runpy.run_path(args.config).items() if not k.startswith('__')})
    cfg.resume_path, cfg.vae_ckpt = args.checkpoint, args.vae_checkpoint
    if args.num_sampling_steps is not None:
        cfg.num_sampling_steps = args.num_sampling_steps
    cfg.test_video_frames, cfg.batch_size = args.test_video_frames, 1
    return args, cfg


def rollout(model, tokenizer, images, poses, cfg):
    """Single-step trajectory and the chained autoregressive one for one keyframe."""
    cond = cfg.condition_frames
    latents = tokenizer.encode_to_z(images[:, -cond:])          # the newest condition_frames images
    pose_all, yaw_all = get_rel_pose(poses)
    pose, yaw = pose_all[:, -cond - 1:], yaw_all[:, -cond - 1:]
    single_step, deltas = None, []
    for t in range(cfg.test_video_frames):
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            traj, new_latents = model.step_eval(latents, pose, yaw, self_pred_traj=True, traj_only=False)
        traj_np = traj[0].cpu().float().numpy()
        if t == 0:
            single_step = traj_np[:, :2].copy()
        deltas.append(traj_np[0].copy())
        # sliding window: drop the oldest pose / latent, append the predicted one
        p, y = traj[:, 0:1, 0:2], traj[:, 0:1, 2:3]
        pose = torch.cat((pose[:, 1:cond], p, p), dim=1)
        yaw = torch.cat((yaw[:, 1:cond], y, y), dim=1)
        latents = torch.cat((latents[:, 1:cond], rearrange(new_latents, '(b f) h w c -> b f (h w) c', f=1)), dim=1)
    return single_step, accumulate_future_traj(np.stack(deltas))


def main():
    args, cfg = parse_args()
    seed_everything(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    dataset = KITScenesEpona(args.eval_set, downsample_fps=cfg.downsample_fps, h=cfg.image_size[0],
                             w=cfg.image_size[1], root=args.root)
    end = len(dataset) if args.end is None else min(args.end, len(dataset))
    indices = list(range(args.start, end))
    model = TrainTransformersDiT(cfg, load_path=cfg.resume_path, local_rank=0, condition_frames=cfg.condition_frames)
    tokenizer = VAETokenizer(cfg, 0)
    model.eval()

    rows = {v: [] for v in VARIANTS}
    loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=1)
    with torch.no_grad():
        for index, (images, poses) in zip(indices, tqdm(loader, desc='Epona')):
            record = dataset.records[index]
            seed_everything(keyframe_seed(record['id']))
            single_step, autoreg = rollout(model, tokenizer, images.cuda(), poses.cuda(), cfg)
            rows['single_step'].append(prediction_record(record, cfg.downsample_fps, single_step, decimals=None))
            rows['autoreg'].append(prediction_record(record, cfg.downsample_fps, autoreg, decimals=None))
    for variant in VARIANTS:
        write_predictions(Path(args.out_dir) / variant / 'predictions.jsonl', rows[variant])
    print('Wrote {} keyframes to {}/{{{}}}/predictions.jsonl'.format(len(indices), args.out_dir, ','.join(VARIANTS)))


if __name__ == '__main__':
    main()
