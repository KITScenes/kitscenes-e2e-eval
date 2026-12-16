# Alpamayo 1, Alpamayo 1.5 and Alpamayo 2 Edge (NVIDIA)

Three reasoning vision-language-action models by NVIDIA, trained on NVIDIA's own driving data, with their
released weights. They write a trajectory and a short explanation of it (chain of causation) per keyframe:

| Model | Code (licence) | Weights (licence) | Input |
|---|---|---|---|
| Alpamayo 1 | [NVlabs/alpamayo](https://github.com/NVlabs/alpamayo) `11a0e01` (Apache-2.0) | [nvidia/Alpamayo-R1-10B](https://huggingface.co/nvidia/Alpamayo-R1-10B) `3300d8f` (OpenMDW-1.1) | 4 cameras × 4 frames (0.3 s), ego history (1.6 s) |
| Alpamayo 1.5 | [NVlabs/alpamayo1.5](https://github.com/NVlabs/alpamayo1.5) `36aeb4c` (Apache-2.0) | [nvidia/Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) `b12f967` (OpenMDW-1.1) | as Alpamayo 1, optionally a navigation instruction |
| Alpamayo 2 Edge | [NVlabs/alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge) `02f55a7` (Apache-2.0) | [nvidia/Alpamayo2-Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) `b92b6aa` (OpenMDW-1.1) | 6 cameras, 3 to 5 frames each (2 s), ego history (2 s), navigation instruction |

The upstream code runs unchanged, with the prompt and sampling settings of NVIDIA's own inference scripts and
one trajectory sample per keyframe. Only the seed is set per keyframe (from the keyframe id), as for Epona and
DiffusionDrive. Alpamayo, Alpamayo 1.5 and Alpamayo 2 are NVIDIA's names for their models; this repository is
not affiliated with or endorsed by NVIDIA.

## What you need

- **Access to the weights:** they are gated on Hugging Face. Accept the terms on each model page and log in
  (`hf auth login`). Alpamayo 1.5 also reads the configuration of
  [nvidia/Cosmos-Reason2-8B](https://huggingface.co/nvidia/Cosmos-Reason2-8B) (gated as well). The weights are
  downloaded into the Hugging Face cache on the first run (about 22 GB each for Alpamayo 1 and 1.5).
- **The PhysicalAI-AV calibration:** the KITScenes cameras are rendered as the cameras of NVIDIA's vehicles,
  whose calibration is part of NVIDIA's
  [PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
  dataset. Its licence does not allow passing the calibration on, so it is not in this repository and the
  adapter has no built-in values: you need your own copy of the dataset, or at least of its `calibration/`
  folder, under NVIDIA's terms. `make_rig.py` reads it once and writes the rig as a small JSON file (see below).
  Keep that file to yourself, as the dataset licence requires.
- **A GPU with bf16 support** (Ampere or newer; Alpamayo 1 and 1.5 use FlashAttention 2, Alpamayo 2 Edge
  PyTorch's SDPA attention, their defaults) and about 30 GB of free memory for Alpamayo 1 and 1.5, 18 GB for
  Alpamayo 2 Edge.

## Environments

Alpamayo 2 Edge needs a newer `transformers` (5.17) than Alpamayo 1 and 1.5 (4.57), so they need **two
environments**. Both are built from the upstream `uv.lock` files (Python 3.12, torch 2.8.0+cu128):

```bash
# Alpamayo 1 and 1.5: the lock file of Alpamayo 1.5 serves both
conda create -n e2e_alpamayo python=3.12 && conda activate e2e_alpamayo && pip install uv
uv export --directory models/alpamayo1.5 --locked --no-dev --no-emit-project --no-hashes > req.txt
uv pip install -r req.txt
uv pip install --no-deps -e models/alpamayo -e models/alpamayo1.5

# Alpamayo 2 Edge
conda create -n e2e_alpamayo2_edge python=3.12 && conda activate e2e_alpamayo2_edge && pip install uv
uv export --directory models/alpamayo2-edge --locked --no-dev --no-emit-project --no-hashes --extra flash > req.txt
uv pip install -r req.txt
uv pip install --no-deps -e models/alpamayo2-edge

# in each environment
uv pip install --no-deps -e .
uv pip install opencv-python-headless
```

Clone the three repositories into `models/` at the commits above first (`run.sh` does this, too, and stops if
the package is not imported from its checkout). We installed `flash-attn==2.8.3` from its prebuilt wheel for
torch 2.8 and CUDA 12, as there was no CUDA compiler to build it; upstream's troubleshooting notes cover other
setups. No other package of this repository is needed: the adapter reads the camera images and the poses from
the evaluation set and the dataset folder.

## Camera rig from PhysicalAI-AV

Once, in an environment with `pandas`, `pyarrow` and `scipy` (`e2e_alpamayo` has them):

```bash
python inference/alpamayo/make_rig.py --paiav /path/to/physicalai-av --out paiav_rig.json
```

It takes, per NVIDIA camera, the median over the clips of the mounting yaw, the principal point and the f-theta
lens polynomial, over the clips of the most common rig (the clips do not all share one). `--every 10` (default)
reads every tenth chunk, which is enough for stable medians. The output holds values from PhysicalAI-AV, so keep
it to yourself and out of any repository.

## Run

```bash
MODEL=alpamayo1      RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh  # e2e_alpamayo
MODEL=alpamayo1_5    RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh  # e2e_alpamayo
MODEL=alpamayo1_5 NAV=command RIG=... KITSCENES_ROOT=...                  bash inference/alpamayo/run.sh  # e2e_alpamayo
MODEL=alpamayo2_edge RIG=paiav_rig.json KITSCENES_ROOT=/path/to/kitscenes bash inference/alpamayo/run.sh  # e2e_alpamayo2_edge
```

It writes `outputs/<model>[_command][_stitched]/predictions.jsonl` (50 points at 10 Hz, 0.1 to 5 s; the models
predict 6.4 s) and `reasoning.jsonl` (the navigation instruction and the model's explanation per keyframe). A
run over the 483 keyframes takes 40 to 60 min on one RTX A6000 or RTX 6000 Ada. `run_alpamayo.py --start/--end` splits the
keyframes into shards for several GPUs; `--save-images N` stores the rendered inputs of the first N keyframes.

## What the adapter does

`kitscenes_alpamayo.py` follows the rule of [inference/README.md](../README.md):

- **Cameras:** every camera a model reads is rendered as a virtual camera of NVIDIA's rig (1920x1080, f-theta
  lens, the mounting yaw from `make_rig.py`) from the KITScenes ring camera that covers most of it, by a pure
  rotation, as for the other models. Pitch and roll and the camera positions are ignored. What the source
  camera does not see stays black, as NVIDIA's 120° cameras see more than KITScenes' 87° cameras; the 30° tele
  camera is cut from the front camera. The frames are taken at the offsets of NVIDIA's loaders, at the nominal
  10 Hz frame times.
- **Ego history:** the past poses in the base frame at the keyframe (x forward, y left, z up), as positions and
  rotations relative to the keyframe, as NVIDIA's loaders give them (1.6 s for Alpamayo 1 and 1.5, 2 s for
  Alpamayo 2 Edge).
- **Navigation instruction** (Alpamayo 1.5 optionally, Alpamayo 2 Edge always): "Turn left", "Turn right" or
  "Continue straight", from the annotated command for the next 5 s with the same three classes as for the
  NAVSIM models (lane changes and overtaking count as straight, a u-turn as left). NVIDIA's examples add a
  distance ("Turn right in 30m"); the KITScenes command is a class without one, so none is given. Alpamayo 1
  has no navigation input.
- **Output:** the first 5 s of the planned (x, y) in the base frame at the keyframe, without an offset.

`CAMERAS=stitched` fills each virtual camera from all six ring cameras instead (each pixel from the camera that
sees it closest to its optical axis), so that the 120° cameras are mostly filled. It is not the main
configuration, as no other model gets merged camera images; we ran it once as a comparison for Alpamayo 1 and
Alpamayo 2 Edge.

## Results

All 483 keyframes of the evaluation set (dataset v2.0.0), one sample per keyframe, scored with
`kitscenes-e2e-eval table --map --collision` (docs/METRICS.md):

| Model | Cameras | ADE@3s ↓ | FDE@3s ↓ | Drivable (strict) ↑ | Lanelet ↑ | Collision-free ↑ |
|---|---|---|---|---|---|---|
| Alpamayo 1 | single | **0.74** | **1.81** | 86.1 | 83.9 | **99.6** |
| Alpamayo 1.5 | single | 0.87 | 2.09 | 86.1 | 83.2 | 98.6 |
| Alpamayo 1.5 + instruction | single | 0.88 | 2.11 | 85.5 | 82.8 | 98.1 |
| Alpamayo 2 Edge + instruction | single | 0.77 | 1.89 | **87.4** | **84.7** | 98.3 |
| Alpamayo 1 | stitched | 0.79 | 1.95 | 87.0 | 84.9 | 99.8 |
| Alpamayo 2 Edge + instruction | stitched | 0.70 | 1.71 | 88.0 | 84.5 | 98.8 |

The first four rows are the main configuration; best values in bold among them. Filling the cameras from all
ring cameras (stitched) helps Alpamayo 2 Edge (ADE@3s 0.77 → 0.70) and not Alpamayo 1 (0.74 → 0.79). The
navigation instruction hardly changes Alpamayo 1.5's scores.

## Limits of the comparison

- **Camera coverage:** KITScenes cannot fill NVIDIA's 120° cameras from one camera, so the models see black
  borders they never saw in training. `CAMERAS=stitched` shows how much this matters.
- **Typical rig, not the training rig per clip:** one median rig stands for all of NVIDIA's vehicles.
- **One sample per keyframe:** the score is of one sampled trajectory, as for every other model here. Scores
  that keep the best of several samples (minADE over k samples) are not comparable with these numbers.
- **Sampling noise:** the trajectory depends on the seed. Seeds are fixed per keyframe, so a run is
  reproducible on the same software and GPU type, but other seeds give slightly different scores.
