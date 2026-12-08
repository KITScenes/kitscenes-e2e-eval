# Epona

[Epona](https://github.com/Kevin-thu/Epona) (MIT), the world model trained on nuPlan, with the released nuPlan
checkpoint. The upstream code is used unchanged at commit `69b24c5`; the adaptations are in this folder.

## Environment

Follow Epona's `requirements.txt`; we ran it with Python 3.10, torch 2.1.0+cu118, torchvision 0.16.0,
deepspeed 0.14.4, transformers 4.39.3, einops 0.6.1 and numpy 1.26.4 (the requirements pin the CUDA 12.1
builds of torch; CUDA 11.8 works as well). Then, in that environment:

```bash
pip install --no-deps -e /path/to/kitscenes-e2e-eval
```

## Run

```bash
KITSCENES_ROOT=/path/to/kitscenes bash inference/epona/run.sh                # 10 and 100 diffusion steps
STEPS=10 KITSCENES_ROOT=/path/to/kitscenes bash inference/epona/run.sh       # only 10
```

It clones Epona into `models/Epona`, downloads the two checkpoints (~6.5 GB) into `models/checkpoints/epona/`
(checksums verified) and writes `outputs/epona/<N>_steps/{single_step,autoreg}/predictions.jsonl` (15 points
at 5 Hz, 0.2 to 3 s). `run_epona.py --start/--end` splits the keyframes into shards for several GPUs.

## What the adapter does

- **Camera** (`kitscenes_dataset.py`): the front ring camera is resampled into nuPlan's front camera CAM_F0
  (intrinsics and mounting rotation) at 1920x1080 and resized to 1024x512, as in Epona's nuPlan training.
- **Poses:** the past ego poses at 5 Hz in the base frame at the keyframe; Epona converts them to relative
  motion itself.
- **Rollout** (`run_epona.py`, after Epona's test scripts): conditioned on the last 10 past frames (2 s), the
  model predicts a trajectory and the next frame, then continues on its own predictions for 15 steps.
  `single_step` is the trajectory predicted from the real frames, `autoreg` the chain of the first steps of all
  15 rollout steps.
- **Randomness:** the diffusion sampling is random. Each keyframe gets its own fixed seed (derived from its id),
  so its result does not depend on the order or on how the keyframes are split into shards, and a rerun on the
  same hardware and software reproduces it.
  *Note:* the Epona results of the KITScenes paper were produced before this change, with one seed (1234) set
  once per run (in shards). Model, inputs and sampler are the same, so the method is unchanged, but each keyframe
  now draws a different random sample: rerun trajectories differ per keyframe, and the averages differ within
  Epona's sampling noise.
