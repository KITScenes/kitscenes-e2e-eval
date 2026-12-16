# TransFuser, LTF, DiffusionDrive and EgoStatusMLP (NAVSIM)

Four planners trained on [NAVSIM](https://github.com/autonomousvision/navsim) (nuPlan / OpenScene), with their
released weights:

| Model | Code (licence) | Weights | Input |
|---|---|---|---|
| TransFuser | [autonomousvision/navsim](https://github.com/autonomousvision/navsim) `0a380a9` (Apache-2.0) | `transfuser_seed_0.ckpt` ([navsim_baselines](https://huggingface.co/autonomousvision/navsim_baselines)) | 3 front cameras, lidar, ego state |
| LTF (Latent TransFuser) | as TransFuser | `ltf_seed_0.ckpt` | 3 front cameras, ego state |
| EgoStatusMLP (ego-state baseline) | as TransFuser | `ego_status_mlp_seed_0.ckpt` | ego state only (velocity, acceleration, command) |
| DiffusionDrive | [hustvl/DiffusionDrive](https://github.com/hustvl/DiffusionDrive) `9b52ed0` (MIT) | `diffusiondrive_navsim_88p1_PDMS` ([hustvl/DiffusionDrive](https://huggingface.co/hustvl/DiffusionDrive)) | 3 front cameras, lidar, ego state |

The upstream code runs unchanged. DiffusionDrive's config holds the authors' local paths for its ResNet-34
backbone and its trajectory anchors; the runner passes the downloaded files instead.

## Environments

NAVSIM and DiffusionDrive (a fork of NAVSIM) both install a Python package called `navsim`, so they need **two
environments**. Follow NAVSIM's [install guide](https://github.com/autonomousvision/navsim/blob/main/docs/install.md)
(`conda env create -f environment.yml`) for each; for DiffusionDrive, add `diffusers==0.32.2 einops` as in its
[install guide](https://github.com/hustvl/DiffusionDrive/blob/main/docs/install.md) (newer `diffusers` fail with
torch 2.0). The NAVSIM data and maps are not needed. We ran both with:

| Python | torch | numpy | opencv-python | nuplan-devkit | diffusers (DiffusionDrive) |
|---|---|---|---|---|---|
| 3.9 | 2.0.1+cu118 | 1.23.4 | 4.9.0.80 | 1.2.0 | 0.32.2 |

These are the only adapters that read the dataset with the [kitscenes API](https://github.com/KIT-MRT/kitscenes)
(for the lidar); in each environment:

```bash
pip install --no-deps -e /path/to/kitscenes-e2e-eval
pip install "kitscenes @ git+https://github.com/KIT-MRT/kitscenes.git@v0.2.0"
```

`run.sh` puts the model's checkout first on `PYTHONPATH`, so a `navsim` package installed in the environment
does not matter as long as the checkout is the one that is imported (`run.sh` checks this).

## Run

```bash
MODEL=transfuser     KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh   # NAVSIM environment
MODEL=ltf            KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh   # NAVSIM environment
MODEL=ego_status_mlp KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh   # NAVSIM environment
MODEL=diffusiondrive KITSCENES_ROOT=/path/to/kitscenes bash inference/navsim/run.sh   # DiffusionDrive environment
```

It clones the code into `models/navsim` or `models/DiffusionDrive`, downloads the weights into
`models/checkpoints/<model>/` (checksums verified) and writes `outputs/<model>/predictions.jsonl` (8 points at
2 Hz, 0.5 to 4 s). `run_navsim.py --start/--end` splits the keyframes into shards for several GPUs.

## What the adapter does

All three models read one frame through NAVSIM's feature builder, which `kitscenes_navsim.py` feeds unchanged:

- **Cameras:** the three front ring cameras are resampled into NAVSIM's CAM_L0, CAM_F0 and CAM_R0 (intrinsics and
  mounting rotation, 1920x1080); the feature builder stitches and crops them as in training.
- **Lidar** (TransFuser, DiffusionDrive): the top lidar sweep at the keyframe, motion-compensated by the kitscenes
  API (with the same orientation source as the evaluation set: `use_imu` follows its `meta.orientation`), raised
  so that the road lies at NAVSIM's ground height (−0.30 m; the base origin's height above the road from the
  API). Returns from the ego vehicle's own body are removed, as they are in NAVSIM's point clouds.
- **Ego state:** velocity and acceleration from a quadratic fit to the positions of the last 0.5 s (past poses
  only). The NAVSIM models rely heavily on this input: with velocity and acceleration set to zero, their error
  grows several-fold.
- **Command:** the annotated command for the next 5 s, as NAVSIM's one-hot (left / straight / right): NAVSIM's
  command is route-based and looks further ahead than the 3 s of nuScenes. Lane changes and overtaking count as
  straight, a u-turn as left.
- **Output:** the planned (x, y) in the base frame at the keyframe, without an offset; the heading is dropped.

## Changes since the KITScenes paper

- **DiffusionDrive:** the seed of its diffusion noise is now fixed per keyframe (from the keyframe id), as for
  Epona; the paper's run set it once and then ran the keyframes in order, so a keyframe's sample depended on the
  keyframes before it. The method is unchanged; per keyframe the trajectories differ within the sampling noise.
  With the paper's seeding, this adapter reproduces its predictions to the millimetre.
- **Calibration:** the camera calibration now comes from the evaluation set (dataset release v2.0.0); the paper's
  runs read an earlier version of the calibration files, which moves the predictions by millimetres.

Effect on all 483 keyframes, scored against the paper's reference trajectories (`build-eval-set --no-imu`), so
that only the adapter differs:

| Model | ADE@3s paper → now | FDE@3s paper → now | ADE@4s paper → now | per keyframe (median / max) |
|---|---|---|---|---|
| TransFuser | 0.95 → 0.95 | 2.24 → 2.24 | 1.48 → 1.48 | 2 mm / 1 cm |
| LTF | 0.94 → 0.94 | 2.24 → 2.24 | 1.48 → 1.48 | 2 mm / 2 cm |
| DiffusionDrive | 0.87 → 0.88 | 2.11 → 2.12 | 1.39 → 1.39 | 9 cm / 4.4 m |

DiffusionDrive's largest per-keyframe changes are keyframes where the new noise picks a different one of its
trajectory modes: at most 4.4 m, where the paper's sample ended 4 m to the left and the new one straight ahead;
otherwise mostly a different speed.
