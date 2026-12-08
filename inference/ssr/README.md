# SSR

[SSR](https://github.com/PeidongLi/SSR) (Apache-2.0), trained on nuScenes, with the released checkpoint.
The upstream code is used unchanged at commit `9b17910`; the adaptations are in this folder.

## Environment

SSR needs CUDA, PyTorch and the OpenMMLab 1.x stack with mmdet3d built from source. Follow SSR's
[install guide](https://github.com/PeidongLi/SSR/blob/main/docs/install.md); we ran it with:

| Python | torch | mmcv-full | mmdet | mmseg | mmdet3d | numpy | other |
|---|---|---|---|---|---|---|---|
| 3.8 | 1.13.1+cu117 | 1.5.2 | 2.25.0 | 0.29.1 | 0.17.1 (from source) | 1.19.5 | nuscenes-devkit 1.1.10, gdown |

Then, in that environment, add this repository's core (no dependencies, so nothing else changes):

```bash
pip install --no-deps -e /path/to/kitscenes-e2e-eval
pip install gdown            # checkpoint download
```

## Run

```bash
KITSCENES_ROOT=/path/to/kitscenes bash inference/ssr/run.sh
```

It clones SSR into `models/SSR`, downloads the checkpoint into `models/checkpoints/ssr/` (checksum verified)
and writes `outputs/ssr/non_temporal/predictions.jsonl` and `outputs/ssr/temporal/predictions.jsonl`
(6 points at 2 Hz, 0.5 to 3 s). On one RTX 6000 Ada the non-temporal variant takes about 10 minutes, the
temporal one about 30 (it processes three frames per keyframe).

## What the adapter does

- **Cameras** (`kitscenes_to_ssr.py`): the six ring cameras are resampled into the six nuScenes cameras
  (intrinsics and mounting rotation: the median over nuScenes v1.0-mini) at 1600x900.
- **Ego state:** SSR reads velocity, acceleration and yaw rate from the CAN bus; they are computed from the
  past poses (10 Hz finite differences).
- **Variants:** non-temporal (the keyframe only) and temporal (also the frames 1 s and 0.5 s before it, for
  SSR's temporal BEV features).
- **Command:** the annotated command for the next 3 s, the window SSR's training command is derived from
  (right / left / straight; lane changes and overtaking count as straight, a u-turn as left).
- **Output:** the trajectory of the given command, converted from SSR's lidar frame (x right, y forward) to the
  base frame (x forward, y left).
- `run_ssr.py` registers an image loader with the camera resampling, a dataset class without nuScenes map
  labels and a model class that returns only the plan; SSR's nuScenes dataset class also opens a lidar sweep
  and map files, for which empty placeholders are written.

## Changes since the KITScenes paper

### Heading wrap in SSR's ego state (fixed in this adapter; SSR itself is unchanged)

SSR inherits from BEVFormer / VAD an ego-state ("CAN bus") input that holds the heading as an angle in
[0°, 360°), the heading change since the previous input frame, and the raw ego quaternion. The adapter of the
paper's runs wrote the poses in the base frame at the keyframe, where the heading is ~0°, right on the 0°/360°
wrap: when a past frame's heading was slightly negative (often only a few millidegrees of steering or
rounding), SSR saw it as ~360° and the temporal variant got a heading change of ~360° within 0.5 s. This
happened for 250 of the 483 keyframes, decided by the sign of a tiny number; a quaternion sign flip (q vs −q,
the same rotation) had a similar effect on a few more.

The adapter now hands SSR the same poses turned by 90° about the vertical axis (positions and orientations
together, `--global-frame rotated`, the default): every heading SSR sees is near 90°, far from the wrap, and the
quaternion is written with qw ≥ 0. Relative motion, velocities and the camera geometry are unchanged.
`--global-frame keyframe` (or `GLOBAL_FRAME=keyframe bash inference/ssr/run.sh`) reproduces the paper's runs.

Effect on all 483 keyframes, scored against the paper's reference trajectories (`build-eval-set --no-imu`), so
that only the adapter differs:

| Variant | ADE@3s paper → now | FDE@3s paper → now | ADE@1s paper → now |
|---|---|---|---|
| SSR (temporal) | 2.27 → **1.42** | 4.35 → **3.04** | 0.90 → **0.48** |
| SSR (non-temp.) | 3.80 → 3.75 | 7.47 → 7.38 | 1.32 → 1.30 |

The temporal variant gains most: on the 250 affected keyframes its ADE@3s drops from 3.04 to 1.46 m, to the
level of the unaffected ones (1.44 → 1.38 m). The non-temporal variant has no previous frame and so no heading
change; it changes slightly only because its absolute heading input is now 90° instead of 0°.

Example: keyframe `376df49b-a6d7-d738-6ae1-d8c976d045c7_0040` (Karlsruhe, "drive straight on"), the vehicle
starts from standstill. In the paper's run the two earlier input frames had a heading of 359.9999° and the
keyframe 0.0000°; SSR (temporal) planned as if driving at ~6 m/s, towards the queued car ahead.

![SSR (temporal) on keyframe 376df49b…_0040 with the naive and the rotated frame](../../docs/images/ssr_heading_fix.jpg)

*Front camera (left) and HD map (right): the recorded trajectory (GT), SSR (temporal) in the keyframe frame of
the paper's runs (naive) and in the rotated frame (this adapter).*

Points in metres (x forward, y left):

| t | reference (GT) | naive (paper's runs) | rotated frame (this adapter) |
|---|---|---|---|
| 0.5 s | 0.19, 0.00 | 2.99, 0.09 | 0.30, −0.01 |
| 1.0 s | 0.53, 0.01 | 5.94, 0.16 | 0.80, −0.01 |
| 1.5 s | 1.05, 0.02 | 8.83, 0.25 | 1.48, −0.03 |
| 2.0 s | 1.87, 0.04 | 11.76, 0.37 | 2.39, −0.04 |
| 2.5 s | 3.13, 0.06 | 14.66, 0.49 | 3.51, −0.05 |
| 3.0 s | 4.76, 0.08 | 17.69, 0.63 | 4.84, −0.06 |

Error at 3 s: 12.95 m (naive) → 0.16 m (rotated frame).

### Other changes (no effect on the predictions)

- The adapter no longer reads the reference future: SSR's future-label slots, which SSR uses only for its own
  nuScenes metrics, stay empty.
- The yaw rate wraps angle differences to [−180°, 180°).
