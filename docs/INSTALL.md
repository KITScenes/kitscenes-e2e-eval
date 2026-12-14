# Installation

The benchmark uses two kinds of environment:

| Environment | Used for | Installs |
|---|---|---|
| **`kitscenes-e2e`** (one) | evaluating predictions (incl. map compliance and collision), generating the evaluation set | this package with the kitscenes API and lanelet2 |
| **one per model** | running a model (inference) | the model's own dependencies, plus this package's numpy-only core |

## 1. The `kitscenes-e2e` environment

```bash
conda create -n kitscenes-e2e python=3.10 -y
conda activate kitscenes-e2e
git clone https://github.com/KITScenes/kitscenes-e2e-eval.git
cd kitscenes-e2e-eval
pip install -e ".[build,map,collision,test]"  # the kitscenes API ("build", "collision"), lanelet2 ("map"), pytest
pytest                              # quick self-test, uses data/kitscenes_e2e_smoke.json
```

- **Only evaluating** ADE / FDE needs no API and no dataset: `pip install -e .` (numpy only) is enough, and
  `kitscenes-e2e-eval evaluate --predictions my_model.jsonl` scores against the shipped evaluation set.
- **Map compliance** (`--map`) needs the extra `map` ([lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2)
  from PyPI) and the dataset's maps (`$KITSCENES_ROOT` or `--root`), not the kitscenes API.
- **Collision** (`--collision`) needs the extra `collision` (the kitscenes API, Python >= 3.9) and the dataset's
  `lidar_top` sweeps.
- **Generating the evaluation set** (`kitscenes-e2e-eval build-eval-set`) needs the extra `build` (the
  [kitscenes API](https://github.com/KIT-MRT/kitscenes), Python >= 3.9) and the dataset.
- **The dataset:** download it as described in the
  [kitscenes API README](https://github.com/KIT-MRT/kitscenes) (access is gated on
  [Hugging Face](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal)) and point `KITSCENES_ROOT` to its
  root. You need the scenes of the `val` and `overlap_train_val` splits.

## 2. Model environments

Every model runs in its own environment, set up as described in the model's folder under `inference/`
(follows in a later release). Each of them also needs this package's core, which reads the evaluation set and
writes predictions. Install it **without dependencies**, so the model environment's own package versions stay
untouched:

```bash
conda activate <model environment>
pip install --no-deps -e /path/to/kitscenes-e2e-eval
```

The core needs Python >= 3.8 and numpy >= 1.19 (tested with Python 3.8 and numpy 1.19.5). It does not need the
kitscenes API; only the adapters of lidar-based models load the lidar sweeps through it (Python >= 3.9).

## Tested versions

| Environment | Python | numpy | Other |
|---|---|---|---|
| `kitscenes-e2e` | 3.10 | 2.2 | kitscenes 0.2.0, lanelet2 1.2.2 |
| core in a model environment | 3.8 | 1.19.5 | |
