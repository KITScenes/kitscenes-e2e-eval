# Inference: zero-shot baselines

Each folder runs one published model, **unchanged and with its released weights**, on the KITScenes
evaluation set and writes a prediction file (docs/PREDICTION_FORMAT.md) that `kitscenes-e2e-eval
evaluate` scores. Nothing is trained or fine-tuned on KITScenes.

| Folder | Model | Trained on | Input | Variants |
|---|---|---|---|---|
| [`ssr/`](ssr/README.md) | SSR | nuScenes | 6 cameras, driving command (3 s) | non-temporal, temporal |
| [`epona/`](epona/README.md) | Epona | nuPlan | front camera, past poses | 10 / 100 diffusion steps × single-step / autoregressive |
| [`uniad_dmad/`](uniad_dmad/README.md) | UniAD, DMAD | nuScenes | 6 cameras, driving command (3 s) | one each |

Every model runs in **its own environment** (see its README), with this repository's core installed
without dependencies (docs/INSTALL.md). The upstream code and the weights are downloaded into `models/` by
the model's `run.sh`, at the commit the results were produced with.

## One rule for all adapters

The adapters only make the KITScenes inputs look like the model's training data where that is necessary, and
they do it the same way for every model, so that the comparison stays fair:

- **Cameras:** every camera image is resampled into the camera of the training data (its intrinsics and
  mounting rotation) by the same homography, `kitscenes_e2e_eval.adapters.virtual_camera_warp`. The target
  cameras are defined in each model's adapter (nuScenes for SSR, UniAD and DMAD, nuPlan's front camera for Epona).
- **Driving command:** the window the model was trained with (SSR, UniAD, DMAD: the next 3 s; Epona takes none).
- **Ego frame:** the BEVFormer-style models (SSR, UniAD, DMAD) get their poses in a frame rotated by 90°, so their
  heading input never sits on its 0°/360° wrap (see inference/ssr/README.md).
- **No trajectory offset:** predictions are written in the base frame at the keyframe, like the reference.
- **No future information:** the models see only the keyframe and the frames before it.

All adapters read the evaluation set through `kitscenes_e2e_eval.adapters` and need neither the kitscenes API
nor the dataset's file formats; only the camera images are read from the dataset folder (`KITSCENES_ROOT`).
