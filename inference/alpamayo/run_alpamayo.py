"""Alpamayo 1, Alpamayo 1.5 or Alpamayo 2 Edge on the KITScenes evaluation set (zero-shot, released weights).

Writes <out-dir>/predictions.jsonl (docs/PREDICTION_FORMAT.md, 10 Hz, 5 s) and <out-dir>/reasoning.jsonl
(the model's chain-of-causation text per keyframe). The models run as in NVIDIA's inference scripts (same
prompt, sampling parameters and one trajectory sample); only the seed is set per keyframe.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import kitscenes_alpamayo as ka
from kitscenes_e2e_eval.adapters import command, dataset_root, prediction_record

MODELS = {
    # name: (HF repo, NVIDIA cameras, history steps, base seed of the upstream script)
    "alpamayo1": ("nvidia/Alpamayo-R1-10B", (0, 1, 2, 6), 16, 42),
    "alpamayo1_5": ("nvidia/Alpamayo-1.5-10B", (0, 1, 2, 6), 16, 42),
    "alpamayo2_edge": ("nvidia/Alpamayo2-Edge", (0, 1, 2, 3, 5, 6), 20, 43),
}
OUT_HZ, OUT_POINTS = 10.0, 50            # the model predicts 64 points at 10 Hz (6.4 s); the reference has 5 s
V1_FRAMES = (-0.3, -0.2, -0.1, 0.0)      # Alpamayo 1 / 1.5: 4 frames per camera
EDGE_FRAMES = {1: (-2.0, -1.0, -0.5, -0.1, 0.0), 6: (-2.0, -1.0, -0.5, -0.1, 0.0)}   # front wide / tele
EDGE_OTHER = (-1.0, -0.1, 0.0)


def keyframe_seed(base, record_id):
    return (base + zlib.crc32(record_id.encode())) % 2 ** 32


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--nav", choices=("none", "command"), default="none",
                   help="navigation text from the 5 s command (Alpamayo 2 Edge requires it)")
    p.add_argument("--cameras", choices=ka.CAMERA_MODES, default="single")
    p.add_argument("--eval-set", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--revision", default=None, help="HF model revision (default: the cached main)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--root", default=None, help="dataset root (default: $KITSCENES_ROOT)")
    p.add_argument("--rig", required=True, help="camera rig JSON written by make_rig.py from PhysicalAI-AV")
    p.add_argument("--save-images", type=int, default=0, help="save the inputs of the first N keyframes")
    # experiment options (defaults = the upstream behaviour)
    p.add_argument("--seed-offset", type=int, default=0, help="added to every keyframe seed (noise estimate)")
    p.add_argument("--ids", default=None, help="file with one record id per line: run only these keyframes")
    p.add_argument("--samples", type=int, default=1,
                   help="trajectory samples per keyframe; the medoid (5 s horizon) is written")
    args = p.parse_args()
    if args.model == "alpamayo2_edge" and args.nav != "command":
        p.error("Alpamayo 2 Edge needs a navigation instruction: --nav command")
    if args.model == "alpamayo1" and args.nav != "none":
        p.error("Alpamayo 1 has no navigation input")
    return args


class V1Runner:
    """Alpamayo 1 and 1.5 (NVlabs/alpamayo, NVlabs/alpamayo1.5 test_inference.py)."""

    def __init__(self, name, repo, revision):
        if name == "alpamayo1":
            from alpamayo_r1 import helper
            from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1 as Model
        else:
            from alpamayo1_5 import helper
            from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5 as Model
        self.name, self.helper = name, helper
        self.model = Model.from_pretrained(repo, revision=revision, dtype=torch.bfloat16).to("cuda")
        self.processor = helper.get_processor(self.model.tokenizer)

    def __call__(self, images, cameras, hist_xyz, hist_rot, nav, seed, samples=1):
        frames = torch.from_numpy(np.stack(images)).permute(0, 1, 4, 2, 3).contiguous()  # (N_cam, T, 3, H, W)
        if self.name == "alpamayo1":
            messages = self.helper.create_message(frames.flatten(0, 1))
        else:
            messages = self.helper.create_message(frames=frames.flatten(0, 1),
                                                  camera_indices=torch.tensor(cameras), nav_text=nav)
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                                    continue_final_message=True, return_dict=True,
                                                    return_tensors="pt")
        data = self.helper.to_device({
            "tokenized_data": inputs,
            "ego_history_xyz": torch.from_numpy(hist_xyz).float()[None, None],
            "ego_history_rot": torch.from_numpy(hist_rot).float()[None, None],
        }, "cuda")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, _, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=data, top_p=0.98, temperature=0.6, num_traj_samples=samples,
                max_generation_length=256, return_extra=True)
        return _medoid(xyz.float().cpu().numpy().reshape(-1, 64, 3), extra["cot"])


class EdgeRunner:
    """Alpamayo 2 Edge (NVlabs/alpamayo2-edge, alpamayo2_edge.inference with its default settings)."""

    def __init__(self, name, repo, revision):
        from alpamayo2_edge.checkpoint import load_model
        from alpamayo2_edge.helper import prepare_model_inputs, to_device
        from alpamayo2_edge.inference import predict
        from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample
        kwargs = {"revision": revision} if revision else {}
        self.model, _ = load_model(repo, device="cuda", **kwargs)
        self.prepare, self.to_device, self.predict = prepare_model_inputs, to_device, predict
        self.bounds, self.validate = CAMERA_PIXEL_BOUNDS, validate_sample

    def __call__(self, images, cameras, hist_xyz, hist_rot, nav, seed, t0_us, offsets, samples=1):
        frames, ids, stamps = [], [], []
        for cam, cam_images, cam_offsets in zip(cameras, images, offsets):
            for img, off in zip(cam_images, cam_offsets):
                frames.append(torch.from_numpy(img).permute(2, 0, 1)[None])
                ids.append(cam)
                stamps.append(t0_us + int(round(off * 1e6)))
        data = {
            "image_frames": torch.stack(frames).contiguous(),
            "camera_indices": torch.tensor(ids, dtype=torch.int64),
            "absolute_timestamps": torch.tensor(stamps, dtype=torch.int64),
            "ego_history_xyz": torch.from_numpy(hist_xyz).float()[None],
            "ego_history_rot": torch.from_numpy(hist_rot).float()[None],
            "nav_text": [nav],
            "camera_pixel_bounds": dict(self.bounds),
            "min_pixels": 163840, "max_pixels": 196608,
            "input_profile": "camera_subsampled", "history_num_steps": 20, "t0_us": t0_us,
        }
        self.validate(data)
        prepared = self.to_device(self.prepare(data, self.model.config, self.model.tokenizer), device="cuda")
        settings = dict(seed=seed, top_p=0.98, top_k=None, temperature=0.6, num_traj_sets=1, num_traj_samples=samples,
                        max_generation_length=256, diffusion_kwargs={"inference_step": 10})
        xyz, _, extra = self.predict(self.model, prepared, settings, "cuda")
        return _medoid(xyz.float().cpu().numpy().reshape(-1, 64, 3), extra.get("cot"))


def _flat(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return [y for item in x for y in _flat(item)]
    return [x]


def _medoid(xyz, cot):
    """The sample with the smallest summed ADE (first 5 s) to the others; with one sample, that sample."""
    xy = xyz[:, :OUT_POINTS, :2]
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1).mean(-1).sum(1)
    k = int(np.argmin(dist))
    cots = _flat(cot) if cot is not None else []
    text = cots[k] if len(cots) == len(xyz) else (cots[0] if cots else None)
    return xyz[k], None if text is None else str(text)


def main():
    args = parse_args()
    repo, cameras, steps, base_seed = MODELS[args.model]
    ka.load_rig(args.rig)
    root = dataset_root(args.root)
    with gzip.open(args.eval_set, "rt") as f:
        eval_set = json.load(f)
    records = eval_set["records"][args.start:args.end]
    if args.ids:
        keep = set(Path(args.ids).read_text().split())
        records = [r for r in records if r["id"] in keep]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    edge = args.model == "alpamayo2_edge"
    runner = (EdgeRunner if edge else V1Runner)(args.model, repo, args.revision)
    print(f"{args.model}: {len(records)} keyframes, nav={args.nav}, cameras={args.cameras}, rig=PhysicalAI-AV median", flush=True)

    preds, texts = [], []
    t_start = time.time()
    for i, record in enumerate(records):
        nav = ka.nav_text(command(record, "5s")) if args.nav == "command" else None
        offsets = [EDGE_FRAMES.get(c, EDGE_OTHER) if edge else V1_FRAMES for c in cameras]
        images = [[ka.render(root, eval_set, record, c, f, args.cameras) for f in ka.frames_before(record, o)]
                  for c, o in zip(cameras, offsets)]
        if i < args.save_images:
            _save_inputs(out / "inputs" / record["id"], cameras, images)
        hist_xyz, hist_rot = ka.ego_history(record, steps)
        seed = keyframe_seed(base_seed + args.seed_offset, record["id"])
        if edge:
            xyz, cot = runner(images, cameras, hist_xyz, hist_rot, nav, seed,
                              t0_us=int(record["keyframe"]) * 100_000, offsets=offsets, samples=args.samples)
        else:
            xyz, cot = runner(images, cameras, hist_xyz, hist_rot, nav, seed, samples=args.samples)
        preds.append(prediction_record(record, OUT_HZ, xyz[:OUT_POINTS, :2]))
        texts.append({"scenario_id": record["scene_id"], "keyframe_id": int(record["keyframe"]),
                      "nav_text": nav, "cot": cot})
        if i % 20 == 0 or i == len(records) - 1:
            rate = (time.time() - t_start) / (i + 1)
            print(f"[{i + 1}/{len(records)}] {rate:.1f} s/keyframe | {record['id']} | nav={nav} | {cot!r:.120}",
                  flush=True)
    suffix = "" if (args.start == 0 and args.end is None) else f"_{args.start}_{args.end}"
    for name, rows in (("predictions", preds), ("reasoning", texts)):
        with open(out / f"{name}{suffix}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    print(f"wrote {len(preds)} predictions to {out}", flush=True)


def _save_inputs(path, cameras, images):
    import cv2
    path.mkdir(parents=True, exist_ok=True)
    for c, cam_images in zip(cameras, images):
        cv2.imwrite(str(path / f"{c}_{ka.RIG[c][0]}.jpg"), cv2.cvtColor(cam_images[-1], cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
