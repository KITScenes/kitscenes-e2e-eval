# kitscenes-e2e-eval

Evaluation of the KITScenes Multimodal end-to-end (planning) benchmark: models predict the ego vehicle's
future trajectory from the sensor data, and the predictions are scored against the recorded trajectory, the
Lanelet2 HD map and the recorded lidar (collisions).

![Zero-shot trajectory predictions for a u-turn in Frankfurt, in the front camera and on the HD map](docs/images/hero.jpg)

*Command "u-turn": the recorded trajectory (GT) and the predictions of five zero-shot models (Epona in two variants), in the front camera
(left) and on the HD map (right). Most models only begin the turn; SSR drives straight on.*

**KITScenes:** [kitscenes.com](https://kitscenes.com/) · [dataset on Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) · [paper](https://arxiv.org/abs/2606.02956) · [kitscenes API](https://github.com/KIT-MRT/kitscenes) · [all KITScenes repositories](https://github.com/KITScenes)

> **Release `0.2.0`** ([CHANGELOG](CHANGELOG.md)): the evaluation set, the displacement errors (ADE / FDE), the
> map compliance (drivable area, lanelets, centreline distance), the collision check against the recorded lidar
> and the inference scripts for the zero-shot baselines of the paper; new in `0.2.0`: NVIDIA's Alpamayo models
> and NAVSIM's EgoStatusMLP baseline. Before `1.0.0`, a minor release may still change the interface.

## Quick start

```bash
pip install -e .                                          # numpy only; full setup: docs/INSTALL.md
kitscenes-e2e-eval evaluate --predictions my_model.jsonl  # ADE / FDE against data/kitscenes_e2e_val.json.gz
kitscenes-e2e-eval table --predictions "Model A=a.jsonl" "Model B=b.jsonl"   # results table (Markdown)
pip install -e ".[map]"                                   # lanelet2, for the map compliance
kitscenes-e2e-eval evaluate --predictions my_model.jsonl --map   # + map compliance ($KITSCENES_ROOT = dataset root)
pip install -e ".[collision]"                             # kitscenes API, for the collision check
kitscenes-e2e-eval evaluate --predictions my_model.jsonl --collision --workers 8 --collision-cache   # + collision (lidar), cached
```

| Document | Content |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | environments: one for evaluation, one per model for inference |
| [docs/PREDICTION_FORMAT.md](docs/PREDICTION_FORMAT.md) | what a prediction file looks like |
| [docs/METRICS.md](docs/METRICS.md) | how ADE / FDE (the paper's convention), the map compliance and the collision are computed |
| [docs/EVAL_SET_FORMAT.md](docs/EVAL_SET_FORMAT.md) | the evaluation set and how it is generated |
| [results/README.md](results/README.md) | results of the supported models (public adapters and the paper's runs) |

## Supported models

Published models, run zero-shot with their released weights; [`inference/`](inference/README.md) holds one
adapter per model, [results/README.md](results/README.md) their results.

| Model | Trained on | Cameras | Lidar | Past frames | Ego state | Command | Output | Inference |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|---|
| [UniAD](https://arxiv.org/abs/2212.10156) | nuScenes | 6 | – | 2 | CAN bus | 3-way, 3 s | 3 s @ 2 Hz | [`uniad_dmad/`](inference/uniad_dmad/README.md) |
| [DMAD](https://arxiv.org/abs/2502.07631) | nuScenes | 6 | – | 2 | CAN bus | 3-way, 3 s | 3 s @ 2 Hz | [`uniad_dmad/`](inference/uniad_dmad/README.md) |
| [SSR](https://arxiv.org/abs/2409.18341) (non-temp. / temporal) | nuScenes | 6 | – | 0 / 2 | CAN bus | 3-way, 3 s | 3 s @ 2 Hz | [`ssr/`](inference/ssr/README.md) |
| [Epona](https://arxiv.org/abs/2506.24113) (SS / AR, 10 / 100 steps) | nuPlan | 1 | – | 10 + poses | past poses | – | 3 s @ 5 Hz | [`epona/`](inference/epona/README.md) |
| [TransFuser](https://arxiv.org/abs/2205.15997) | NAVSIM | 3 | ✓ | – | velocity, accel. | 4-way, 5 s | 4 s @ 2 Hz | [`navsim/`](inference/navsim/README.md) |
| [LTF](https://arxiv.org/abs/2205.15997) | NAVSIM | 3 | – | – | velocity, accel. | 4-way, 5 s | 4 s @ 2 Hz | [`navsim/`](inference/navsim/README.md) |
| [DiffusionDrive](https://arxiv.org/abs/2411.15139) | NAVSIM | 3 | ✓ | – | velocity, accel. | 4-way, 5 s | 4 s @ 2 Hz | [`navsim/`](inference/navsim/README.md) |
| [EgoStatusMLP](https://github.com/autonomousvision/navsim) | NAVSIM | – | – | – | velocity, accel. | 4-way, 5 s | 4 s @ 2 Hz | [`navsim/`](inference/navsim/README.md) |
| [Alpamayo 1](https://huggingface.co/nvidia/Alpamayo-R1-10B) | NVIDIA data | 4 | – | 3 | past poses | – | 6.4 s @ 10 Hz | [`alpamayo/`](inference/alpamayo/README.md) |
| [Alpamayo 1.5](https://huggingface.co/nvidia/Alpamayo-1.5-10B) (± instruction) | NVIDIA data | 4 | – | 3 | past poses | – / text, 5 s | 6.4 s @ 10 Hz | [`alpamayo/`](inference/alpamayo/README.md) |
| [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) | NVIDIA data | 6 | – | 2–4 | past poses | text, 5 s | 6.4 s @ 10 Hz | [`alpamayo/`](inference/alpamayo/README.md) |

CAN bus: the nuScenes ego-state vector (velocity, acceleration, yaw rate, heading), here derived from the
recorded past poses. Command: 3-way = left / straight / right; 4-way adds "unknown", which is never issued
here; the window (next 3 s or 5 s) matches the model's training; text = navigation instruction ("Turn left" /
"Turn right" / "Continue straight"). SS / AR: single-step / autoregressive rollout. Past frames per camera.

## Design: one evaluation-set file

The evaluation set is a single JSON file in `data/` (format: [docs/EVAL_SET_FORMAT.md](docs/EVAL_SET_FORMAT.md)).
It holds everything the evaluation and the inference adapters need besides the sensor data: the keyframes, the
reference trajectories, the keyframe poses, the camera calibration and the driving commands.

The file was generated from the dataset with the [kitscenes API](https://github.com/KIT-MRT/kitscenes) and
checked against it. It exists so that the inference does **not** depend on the API: the models run in their own,
often older environments (some on Python 3.8, which the API does not support), and each adapter only reads this
file plus the camera images. The one exception for now is lidar: the adapters of lidar-based models load the
sweeps through the API, which motion-compensates them. The evaluation itself needs neither the API nor torch.

**Note on the reference trajectories.** The evaluation set uses the vehicle orientation of the kitscenes API's
default, in which the roll and pitch of the recorded poses are refined with the IMU gyro (positions are not
changed). The reference trajectories of the KITScenes paper were made from the recorded poses without this
refinement. In the keyframe frame the two differ by a few millimetres in x/y on average (at most 3.6 cm at 3 s)
and by up to 28 cm in z at 3 s. For the eleven models of the paper this leaves ADE and FDE at 3 s unchanged at two
decimals (mean differences below 0.1 mm, at most 3.6 cm for a single keyframe). `kitscenes-e2e-eval
build-eval-set --no-imu` generates the evaluation set with the paper's reference trajectories.

## Authors

Frank Bieder (maintainer) and Fabian Konstantinidis; the collision check is by Frank Bieder,
[Julian Truetsch](https://github.com/jtruetsch) and [Willi Poh](https://github.com/w-poh).

## License

This repository is licensed under Apache-2.0 (see `LICENSE` and `NOTICE`), **except** for the folders listed
below. Each of them states its own licence in its `README.md`, and that licence applies to every file in it:

| Folder | Licence |
|---|---|
| [`data/`](data/README.md) | derived from the KITScenes Multimodal dataset: the dataset's terms ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and the KITScenes terms), not Apache-2.0 |
| [`docs/images/`](docs/images/README.md) | figures made from the dataset's images and maps: the dataset's terms, as `data/` |

The KITScenes Multimodal **dataset** itself is not covered by Apache-2.0 either. Access is gated on Hugging Face;
by requesting access you agree to use the data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
together with the additional KITScenes terms on the
[dataset page](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal).

## Citation

If you use this benchmark in research, please cite:

**The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset**
[arXiv:2606.02956](https://arxiv.org/abs/2606.02956)

```bibtex
@misc{schwarzkopf2026kitscenes,
      title={The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset},
      author={Richard Schwarzkopf and Fabian Immel and Alexander Blumberg and Jonas Merkert and Nils Rack and Kaiwen Wang and Fabian Konstantinidis and Julian Truetsch and Carlos Fernandez and Annika Bätz and Kevin Rösch and Marlon Steiner and Willi Poh and Yinzhe Shen and Royden Wagner and Felix Hauser and Dominik Strutz and Jaime Villa and Gleb Stepanov and Holger Caesar and Ömer Şahin Taş and Frank Bieder and Jan-Hendrik Pauls and Christoph Stiller},
      year={2026},
      eprint={2606.02956},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.02956},
}
```
