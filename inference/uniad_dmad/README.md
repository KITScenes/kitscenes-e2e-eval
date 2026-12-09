# UniAD and DMAD

[UniAD](https://github.com/OpenDriveLab/UniAD) (Apache-2.0) and [DMAD](https://github.com/shenyinzhe/DMAD)
(Apache-2.0), both trained on nuScenes, with their released stage-2 checkpoints (`uniad_base_e2e.pth`,
`dmad_stage2.pth`). The upstream code is used at UniAD `532fc33` (v1, `main`) and DMAD `34286b6`; the
adaptations are in this folder. DMAD runs unchanged. UniAD gets a small patch (`uniad.patch`) so that it runs
without nuScenes labels: its occupancy and map heads compare their outputs with labels for metrics only, and the
patch lets them skip that; it also reads the driving command from the image metadata. DMAD's upstream code runs
without such a patch.

## Environment

Both run in one environment with the OpenMMLab 1.x stack; follow DMAD's
[install guide](https://github.com/shenyinzhe/DMAD/blob/main/docs/INSTALL.md). We ran it with:

| Python | torch | mmcv-full | mmdet | mmseg | mmdet3d | numpy | numba |
|---|---|---|---|---|---|---|---|
| 3.8 | 1.9.1+cu111 | 1.4.0 | 2.14.0 | 0.14.1 | 0.17.1 (from source) | 1.21.6 | 0.55.2 |

numpy and numba deviate from DMAD's pins (1.20.0 / 0.48): numba 0.48 crashes on import with numpy 1.20, and
OpenCV 4.10 needs numpy >= 1.21. With numba >= 0.49, mmdet3d 0.17.1 needs `numba.errors` replaced by
`numba.core.errors` in `mmdet3d/datasets/pipelines/data_augment_utils.py`. Then, in that environment:

```bash
pip install --no-deps -e /path/to/kitscenes-e2e-eval
```

## Run

```bash
MODEL=dmad  KITSCENES_ROOT=/path/to/kitscenes bash inference/uniad_dmad/run.sh
MODEL=uniad KITSCENES_ROOT=/path/to/kitscenes bash inference/uniad_dmad/run.sh
```

It clones the model into `models/UniAD` or `models/DMAD` (and applies `uniad.patch` to UniAD), downloads the
checkpoint and the motion anchors into `models/checkpoints/<model>/` (checksums verified) and writes
`outputs/<model>/predictions.jsonl` (6 points at 2 Hz, 0.5 to 3 s). `run_uniad_dmad.py --start/--end` splits
the keyframes into shards for several GPUs.

## What the adapter does

- **Cameras** (`kitscenes_dataset.py`): the six ring cameras are resampled into the six nuScenes cameras
  (intrinsics and mounting rotation: the median over nuScenes v1.0-mini) at 1600x900, as for SSR.
- **Input queue:** three frames per keyframe (1 s and 0.5 s before it, and the keyframe), for the models'
  temporal BEV features; the temporal state is reset for every keyframe.
- **Ego state:** velocity, acceleration and yaw rate for the CAN bus from backward differences of the past poses.
- **Command:** the annotated command for the next 3 s (right / left / straight; lane changes and overtaking count
  as straight, a u-turn as left).
- **Ego frame:** the poses are handed over in the same rotated frame as for SSR (see below).
- **Output:** the planned trajectory (`sdc_traj_all`), converted from nuScenes lidar axes (x right, y forward) to the
  base frame (x forward, y left).

The UniAD and DMAD numbers of the KITScenes paper were produced with the KITScenes adapter that is also part of the
DMAD repository (`tools/kitscenes/`, `docs/KITSCENES.md`); this folder reimplements it for the evaluation set of
this repository.

## Changes since the KITScenes paper

### Heading wrap in the ego state (fixed in this adapter; UniAD and DMAD are unchanged)

UniAD and DMAD use the same BEVFormer-style ego-state input as SSR, and the paper's runs had the same problem
(see [inference/ssr/README.md](../ssr/README.md#changes-since-the-kitscenes-paper)): with the poses in the frame of
the keyframe, the heading sits at the 0°/360° wrap, and for 253 of the 483 keyframes the models saw a heading
change of ~360° between their input frames. This adapter hands over the poses in the rotated frame instead
(`--global-frame rotated`, the default); `--global-frame keyframe` (or `GLOBAL_FRAME=keyframe`) reproduces the
paper's runs.

Effect on all 483 keyframes, scored against the paper's reference trajectories (`build-eval-set --no-imu`), so
that only the adapter differs:

| Model | ADE@3s paper → now | FDE@3s paper → now | ADE@1s paper → now |
|---|---|---|---|
| UniAD | 2.32 → **1.33** | 4.63 → **2.83** | 0.91 → **0.53** |
| DMAD | 2.28 → **1.24** | 4.47 → **2.64** | 0.93 → **0.51** |

On the keyframes affected by the wrap (253 here: a past input frame on the other side of 0°/360° than the
keyframe), ADE@3s drops from 3.26 to 1.39 m (UniAD) and from 3.20 to 1.24 m (DMAD), to the level of the
unaffected ones (UniAD 1.29 → 1.26 m, DMAD 1.27 → 1.23 m).

With `--global-frame keyframe`, this adapter reproduces the paper's predictions: median deviation 2 mm, ADE@3s
2.33 (UniAD) and 2.31 (DMAD) instead of 2.32 and 2.28. About 20 keyframes per model deviate by more than 10 cm;
most of them have a past heading within a few hundredths of a degree of 0°, where differences at the rounding
level of the poses decide on which side of the wrap the model sees it.
