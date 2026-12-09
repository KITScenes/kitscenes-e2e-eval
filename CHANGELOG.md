# Changelog

`kitscenes-e2e-eval`, the evaluation of the KITScenes Multimodal end-to-end (planning) benchmark. It follows
[Semantic Versioning](https://semver.org), like the kitscenes API: before `1.0.0`, a minor release (`0.1` → `0.2`)
may change the interface and a patch release (`0.1.0` → `0.1.1`) fixes bugs.

## Unreleased

- Repository set up: licence, package skeleton.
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
- Map compliance: interface only, reported as "—" until its release.
- The core (evaluation, evaluation-set reader) runs on Python >= 3.8 with numpy >= 1.19, for old model
  environments ([docs/INSTALL.md](docs/INSTALL.md)).
- Zero-shot inference for SSR, Epona, UniAD, DMAD, TransFuser, LTF and DiffusionDrive (`inference/`), with shared
  adapter helpers (`kitscenes_e2e_eval.adapters`).
- SSR, UniAD, DMAD: the ego poses are handed over in a frame rotated by 90°, away from the 0°/360° heading wrap
  that the KITScenes paper's runs hit (ADE@3s: SSR temporal 2.27 → 1.42, UniAD 2.32 → 1.33, DMAD 2.28 → 1.24);
  `--global-frame keyframe` reproduces the paper's runs.
- Epona, DiffusionDrive: a fixed random seed per keyframe, so results do not depend on the order or sharding of
  the keyframes.
