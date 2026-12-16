# Inference: zero-shot baselines

Each folder runs one published model, **unchanged and with its released weights**, on the KITScenes
evaluation set and writes a prediction file (docs/PREDICTION_FORMAT.md) that `kitscenes-e2e-eval
evaluate` scores. Nothing is trained or fine-tuned on KITScenes.

| Folder | Model | Trained on | Input | Variants |
|---|---|---|---|---|
| [`ssr/`](ssr/README.md) | SSR | nuScenes | 6 cameras, driving command (3 s) | non-temporal, temporal |
| [`epona/`](epona/README.md) | Epona | nuPlan | front camera, past poses | 10 / 100 diffusion steps × single-step / autoregressive |
| [`uniad_dmad/`](uniad_dmad/README.md) | UniAD, DMAD | nuScenes | 6 cameras, driving command (3 s) | one each |
| [`navsim/`](navsim/README.md) | TransFuser, LTF, DiffusionDrive | NAVSIM (nuPlan) | 3 front cameras, lidar (not LTF), ego state, driving command (5 s) | one each |
| [`alpamayo/`](alpamayo/README.md) | Alpamayo 1, Alpamayo 1.5, Alpamayo 2 Edge | NVIDIA's driving data | 4 or 6 cameras, past poses, navigation instruction (5 s; 1.5 optional, Edge always) | 1.5 without / with instruction |

Every model runs in **its own environment** (see its README), with this repository's core installed
without dependencies (docs/INSTALL.md). The upstream code and the weights are downloaded into `models/` by
the model's `run.sh`, at the commit the results were produced with.

## One rule for all adapters

The adapters only make the KITScenes inputs look like the model's training data where that is necessary, and
they do it the same way for every model, so that the comparison stays fair:

- **Cameras:** every camera image is resampled into the camera of the training data (its intrinsics and
  mounting rotation) by the same homography, `kitscenes_e2e_eval.adapters.virtual_camera_warp`. The target
  cameras are defined in each model's adapter (nuScenes for SSR, UniAD and DMAD, nuPlan's front camera for Epona,
  NAVSIM's three front cameras for TransFuser, LTF and DiffusionDrive, NVIDIA's f-theta cameras for
  Alpamayo, whose calibration `make_rig.py` reads from your copy of PhysicalAI-AV).
- **Driving command:** the window that matches the model's training (SSR, UniAD, DMAD: the next 3 s; the NAVSIM
  models, whose command is route-based, and Alpamayo: the next 5 s; Epona takes none).
- **Ego frame:** the BEVFormer-style models (SSR, UniAD, DMAD) get their poses in a frame rotated by 90°, so their
  heading input never sits on its 0°/360° wrap (see inference/ssr/README.md).
- **No trajectory offset:** predictions are written in the base frame at the keyframe, like the reference.
- **No future information:** the models see only the keyframe and the frames before it.
- **Fixed seeds:** models that sample (Epona, DiffusionDrive, Alpamayo) are seeded per keyframe, so a result does not
  depend on the order or the sharding of the keyframes.

All adapters read the evaluation set through `kitscenes_e2e_eval.adapters`; the camera images are read from the
dataset folder (`KITSCENES_ROOT`). Only the NAVSIM adapter (TransFuser, LTF, DiffusionDrive) also needs the
kitscenes API, which loads and motion-compensates the lidar sweeps.
