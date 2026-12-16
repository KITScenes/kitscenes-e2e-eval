# Changelog

`kitscenes-e2e-eval`, the evaluation of the KITScenes Multimodal end-to-end (planning) benchmark. It follows
[Semantic Versioning](https://semver.org), like the kitscenes API: before `1.0.0`, a minor release (`0.1` → `0.2`)
may change the interface and a patch release (`0.1.0` → `0.1.1`) fixes bugs.

## 0.2.0 — 2026-12-16

New models; the evaluation and the evaluation set are unchanged, the results of the 0.1.0 models too.

- NAVSIM adapter: the camera images are read through the kitscenes API (`Frame.image`) instead of from the file
  paths; the inputs are bit-identical (the ring cameras ship no image correction).
- NAVSIM: EgoStatusMLP, NAVSIM's ego-state-only baseline (`MODEL=ego_status_mlp`, released weights), as a reference
  for how much the sensors add.
- Alpamayo 1, Alpamayo 1.5 (with or without navigation instruction) and Alpamayo 2 Edge (NVIDIA), released
  weights (`inference/alpamayo/`). The camera rig is read from the user's own copy of PhysicalAI-AV
  (`make_rig.py`); the repository holds no calibration values.
- `results/README.md`: EgoStatusMLP and the Alpamayo models.

## 0.1.0 — 2026-12-14

First release.

- Evaluation-set format `kitscenes-e2e-eval/eval-set` v1 and driving-instructions format v1
  ([docs/EVAL_SET_FORMAT.md](docs/EVAL_SET_FORMAT.md)).
- `data/`: the driving instructions of the `val` set (version 1.0.0, 483 keyframes), the evaluation set generated
  from them for dataset release v2.0.0, and a 4-keyframe smoke-test file.
- `kitscenes-e2e-eval build-eval-set`: generates the evaluation set with the kitscenes API (`pip install ".[build]"`);
  `--no-imu` for the reference trajectories of the KITScenes paper.
- `kitscenes_e2e_eval.poses`: pose conversions (numpy only).
- `kitscenes-e2e-eval evaluate`: ADE / FDE at 1–5 s in the convention of the KITScenes paper (5 Hz grid), ADE@3s per
  scenario, JSON output; no extrapolation beyond a prediction's last point unless `--extrapolate`
  ([docs/METRICS.md](docs/METRICS.md), [docs/PREDICTION_FORMAT.md](docs/PREDICTION_FORMAT.md)).
- `kitscenes-e2e-eval table`: Markdown results table for several prediction files.
- Map compliance (`--map`, extra `map` = lanelet2, the dataset's maps): drivable-area compliance strict (vehicle
  lanelets) and paved (bicycle, emergency and bus lanes too), lanelet compliance (routing graph) and the
  centreline distance at 3 s, on one 5 Hz grid interpolated from the keyframe for every model
  ([docs/METRICS.md](docs/METRICS.md)). Differences to the KITScenes paper: one grid instead of each model's own
  rate, the paved metric, vehicle lanelets only in the lanelet check and the centreline distance, and "compliance"
  instead of "survival". `kitscenes-e2e-eval table --map` loads each map once for all files.
- Collision (`--collision`, extra `collision` = kitscenes API, the dataset's `lidar_top` sweeps): collision-free
  rate at 3 s against the recorded lidar as a non-reactive log replay, with the direction of each collision.
  Same grid, box and heading as the map compliance; differences to the KITScenes paper: one grid instead of each
  model's own rate, the map-compliance heading, no lateral range limit ([docs/METRICS.md](docs/METRICS.md)).
  `--workers` reads the sweeps in parallel; `--collision-cache` keeps the occupancy layers for later runs, which
  then need neither the sweeps nor the kitscenes API.
- The core (evaluation, evaluation-set reader) runs on Python >= 3.8 with numpy >= 1.19, for old model
  environments ([docs/INSTALL.md](docs/INSTALL.md)).
- Zero-shot inference for SSR, Epona, UniAD, DMAD, TransFuser, LTF and DiffusionDrive (`inference/`), with shared
  adapter helpers (`kitscenes_e2e_eval.adapters`).
- SSR, UniAD, DMAD: the ego poses are handed over in a frame rotated by 90°, away from the 0°/360° heading wrap
  that the KITScenes paper's runs hit (ADE@3s: SSR temporal 2.27 → 1.42, UniAD 2.32 → 1.33, DMAD 2.28 → 1.24);
  `--global-frame keyframe` reproduces the paper's runs.
- Epona, DiffusionDrive: a fixed random seed per keyframe, so results do not depend on the order or sharding of
  the keyframes.
- `results/`: results of all supported models at 3 s and up to 5 s, for the public adapters and the KITScenes
  paper's runs; README: list of the supported models with their training data and inputs.
