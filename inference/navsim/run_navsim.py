"""Run the unmodified NAVSIM planners (TransFuser, LTF, DiffusionDrive, EgoStatusMLP) on the KITScenes evaluation set.

The model's code must come first on PYTHONPATH (run.sh does this):
  transfuser, ltf, ego_status_mlp -> NAVSIM (autonomousvision/navsim)
  diffusiondrive   -> DiffusionDrive (hustvl/DiffusionDrive, its own fork of NAVSIM)
Both install a package called ``navsim``, so they need separate environments.

Writes ``<out-dir>/predictions.jsonl``: 8 points at 2 Hz (0.5 to 4 s), x forward, y left, in the base frame
at the keyframe. The model's heading output is dropped.
"""
import argparse
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

import navsim  # noqa: E402

from kitscenes_navsim import KITScenesNavsim  # noqa: E402
from kitscenes_e2e_eval.adapters import prediction_record, write_predictions  # noqa: E402

MODELS = {
    'transfuser': 'transfuser_seed_0.ckpt',       # camera + lidar
    'ltf': 'ltf_seed_0.ckpt',                     # camera only (latent lidar)
    'diffusiondrive': 'diffusiondrive_navsim_88p1_PDMS.pth',
    'ego_status_mlp': 'ego_status_mlp_seed_0.ckpt',  # ego state only (velocity, acceleration, command)
}
DD_BACKBONE = 'resnet34_a1_in1k_pytorch_model.bin'
DD_ANCHORS = 'kmeans_navsim_traj_20.npy'
SEED = 0


def keyframe_seed(record_id):
    """Seed of one keyframe (DiffusionDrive's diffusion noise): fixed per keyframe id, so a result does not
    depend on the order or the sharding.

    Note: the DiffusionDrive results of the KITScenes paper were made with the seed set once per run (SEED),
    so a keyframe's noise depended on the keyframes before it (inference/navsim/README.md).
    """
    return (SEED + zlib.crc32(record_id.encode())) % 2 ** 32


def build_agent(model, checkpoint_dir):
    """The agent, its output rate (Hz) and number of points."""
    if model == 'diffusiondrive':
        from navsim.agents.diffusiondrive.transfuser_agent import TransfuserAgent
        from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
        # the config's defaults are the authors' local paths for the backbone and the anchors
        config = TransfuserConfig(bkb_path=str(checkpoint_dir / DD_BACKBONE),
                                  plan_anchor_path=str(checkpoint_dir / DD_ANCHORS))
        agent = TransfuserAgent(config=config, lr=6e-4, checkpoint_path=str(checkpoint_dir / MODELS[model]))
        sampling = config.trajectory_sampling
    elif model == 'ego_status_mlp':
        from navsim.agents.ego_status_mlp_agent import EgoStatusMLPAgent
        # hidden_layer_dim as in NAVSIM's config (agent/ego_status_mlp_agent.yaml)
        agent = EgoStatusMLPAgent(hidden_layer_dim=512, lr=1e-4, checkpoint_path=str(checkpoint_dir / MODELS[model]))
        agent.initialize()   # strict checkpoint load
        sampling = agent._trajectory_sampling
    else:
        from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
        from navsim.agents.transfuser.transfuser_config import TransfuserConfig
        agent = TransfuserAgent(config=TransfuserConfig(latent=model == 'ltf'), lr=1e-4,
                                checkpoint_path=str(checkpoint_dir / MODELS[model]))
        agent.initialize()   # strict checkpoint load
        sampling = agent._trajectory_sampling
    return agent, 1.0 / sampling.interval_length, sampling.num_poses


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--model', required=True, choices=list(MODELS))
    parser.add_argument('--eval-set', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--checkpoint-dir', required=True, type=Path)
    parser.add_argument('--root', default=None, help='dataset root (default: $KITSCENES_ROOT)')
    parser.add_argument('--start', type=int, default=0, help='first keyframe index (for sharding)')
    parser.add_argument('--end', type=int, default=None, help='end keyframe index, exclusive')
    return parser.parse_args()


def main():
    args = parse_args()
    print('navsim package: {}'.format(Path(navsim.__file__).parent))
    device = torch.device('cuda')
    dataset = KITScenesNavsim(args.eval_set, root=args.root)
    agent, hz, num_poses = build_agent(args.model, args.checkpoint_dir)
    agent.eval().to(device)
    builders = agent.get_feature_builders()

    end = len(dataset) if args.end is None else min(args.end, len(dataset))
    rows = []
    for index in tqdm(range(args.start, end), desc=args.model):
        record = dataset.records[index]
        agent_input = dataset.agent_input(index, sensors=args.model != 'ego_status_mlp')
        features = {}
        for builder in builders:
            features.update(builder.compute_features(agent_input))
        features = {k: v.unsqueeze(0).to(device) for k, v in features.items()}
        seed = keyframe_seed(record['id'])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        with torch.no_grad():
            trajectory = agent(features)['trajectory'][0].cpu().numpy()   # (num_poses, 3): x, y, heading
        assert trajectory.shape[0] == num_poses and np.isfinite(trajectory).all(), record['id']
        rows.append(prediction_record(record, hz, trajectory[:, :2]))
    out = os.path.join(args.out_dir, 'predictions.jsonl')
    write_predictions(out, rows)
    print('Wrote {} predictions ({} points at {:g} Hz) to {}'.format(len(rows), num_poses, hz, out))


if __name__ == '__main__':
    main()
