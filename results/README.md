# Results

Zero-shot results of the models in [`inference/`](../inference/README.md) on the evaluation set
[`data/kitscenes_e2e_val.json.gz`](../data/README.md) (483 keyframes, KITScenes Multimodal v2.0.0), scored with
this repository at release `0.2.0`. No model is trained or fine-tuned on KITScenes.

Two sets of predictions:

- **Public adapters** (this release): the predictions of `inference/*/run.sh`. These are the numbers to compare with.
- **Paper runs**: the predictions behind the KITScenes paper, scored with the same evaluation.

The adapters changed in two places since the paper's runs (details in [`inference/README.md`](../inference/README.md)):

- **Heading wrap (UniAD, DMAD, SSR):** the paper's runs passed the ego heading at its 0°/360° wrap; the adapters
  now use a frame rotated by 90° ([`inference/ssr/README.md`](../inference/ssr/README.md)). This roughly halves
  the 3 s error of UniAD, DMAD and SSR (temporal).
- **Seeds (Epona, DiffusionDrive):** sampling is seeded per keyframe; the results change only within the noise
  of the sampling.

EgoStatusMLP (NAVSIM's ego-state-only baseline) and the Alpamayo models (NVIDIA) were added after the paper
and have no paper runs.

All numbers below are recomputed with the checks of this release ([`docs/METRICS.md`](../docs/METRICS.md)).
The displacement errors of the paper runs equal the paper's tables. The map-compliance and collision columns
are this repository's checks: the drivable columns refine the paper's single drivable metric, and the
collision check is a reimplementation, so these columns can differ slightly from the paper.

**Columns.** ADE / FDE in metres, in the paper's convention (5 Hz grid). Categories are the 3 s scenario tags
(selected, construction zone, overtaking or lane change, intersection, night, nominal; n per column).
Drv. strict / Drv. paved / Lanelet: % of keyframes whose vehicle footprint stays compliant up to 3 s.
CL dist.: median distance to the nearest vehicle-lane centreline at 3 s, in metres. Coll.-free: % of
keyframes without a collision with the recorded lidar up to 3 s. Best value bold, second-best underlined;
reference rows are not ranked.

## Public adapters

### 3 s

| Model | FDE@3s ↓ | ADE@3s ↓ | selec. (3) ↓ | constr. (3) ↓ | overt. (47) ↓ | inters. (153) ↓ | night (63) ↓ | nom. (212) ↓ | Drv. strict ↑ | Drv. paved ↑ | Lanelet ↑ | CL dist. ↓ | Coll.-free ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UniAD | 2.83 | 1.33 | 1.22 | 1.63 | 1.36 | 1.40 | 1.53 | 1.21 | 62.1 | 71.8 | 57.3 | 0.59 | 89.2 |
| DMAD | 2.65 | 1.24 | 0.74 | 1.26 | 1.47 | 1.27 | 1.35 | 1.14 | 62.7 | 71.6 | 55.5 | 0.54 | 87.8 |
| SSR (non-temp.) | 7.38 | 3.75 | 1.69 | 1.49 | 4.43 | 2.68 | 5.64 | 3.89 | 70.6 | 81.4 | 67.5 | 0.68 | 86.5 |
| SSR (temporal) | 3.04 | 1.42 | 1.58 | 1.09 | 1.64 | 1.54 | 1.63 | 1.22 | 64.4 | 78.1 | 60.2 | 0.79 | 90.1 |
| Epona (AR, 10) | 7.12 | 3.28 | 2.08 | 4.18 | 3.57 | 2.88 | 4.36 | 3.20 | 81.6 | 90.9 | 79.3 | <u>0.40</u> | 93.2 |
| Epona (AR, 100) | 5.65 | 2.60 | 1.49 | 3.85 | 2.97 | 2.19 | 3.50 | 2.56 | 75.2 | 85.1 | 71.0 | 0.45 | 94.0 |
| Epona (SS, 10) | 3.75 | 1.82 | 1.55 | 3.00 | 2.18 | 1.62 | 2.66 | 1.64 | 80.3 | 90.5 | 77.6 | 0.41 | 96.7 |
| Epona (SS, 100) | 3.78 | 1.83 | 1.49 | 3.02 | 2.21 | 1.66 | 2.58 | 1.63 | 78.5 | 88.4 | 75.4 | 0.41 | 96.9 |
| TransFuser | 2.24 | 0.95 | <u>0.61</u> | 0.92 | 1.13 | 0.94 | 1.02 | 0.90 | 77.8 | 87.0 | 73.7 | 0.56 | 95.7 |
| LTF | 2.24 | 0.94 | 0.69 | 1.07 | 1.02 | 0.95 | 1.09 | 0.88 | 81.2 | 89.4 | 77.8 | 0.54 | 95.4 |
| DiffusionDrive | 2.12 | 0.88 | 0.79 | 0.80 | 0.96 | <u>0.90</u> | 0.97 | 0.82 | 83.6 | 91.5 | 80.5 | 0.51 | 96.7 |
| EgoStatusMLP | 2.34 | 0.95 | **0.50** | 1.01 | 1.11 | 1.03 | 0.88 | 0.88 | 65.0 | 76.6 | 60.2 | 0.68 | 89.0 |
| Alpamayo 1 | **1.81** | **0.74** | 0.81 | 1.35 | **0.80** | **0.77** | <u>0.66</u> | <u>0.72</u> | <u>86.1</u> | 93.0 | <u>83.9</u> | 0.45 | **99.6** |
| Alpamayo 1.5 | 2.09 | 0.87 | 0.63 | <u>0.75</u> | 0.96 | 0.94 | 0.80 | 0.82 | <u>86.1</u> | **93.8** | 83.2 | 0.47 | <u>98.6</u> |
| Alpamayo 1.5 + instruction | 2.11 | 0.88 | 0.64 | 0.76 | 0.98 | 0.96 | 0.80 | 0.83 | 85.5 | <u>93.2</u> | 82.8 | 0.46 | 98.1 |
| Alpamayo 2 Edge + instruction | <u>1.89</u> | <u>0.77</u> | 1.03 | **0.63** | <u>0.83</u> | <u>0.90</u> | **0.62** | **0.68** | **87.4** | 92.3 | **84.7** | **0.35** | 98.3 |
| *Constant velocity (ref.)* | 3.50 | 1.39 | 1.32 | 3.61 | 1.41 | 1.88 | 1.06 | 1.10 | 75.2 | 81.8 | 72.3 | 0.43 | 87.8 |
| *Ground truth (ref.)* | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 91.5 | 95.7 | 90.3 | 0.31 | 100.0 |

### Up to 5 s

Predictions shorter than 5 s are extended at constant velocity from their last two points, as in the
paper's appendix table. UniAD, DMAD and SSR use the 3 s driving command, the NAVSIM models and Alpamayo the
5 s command; Alpamayo predicts 6.4 s, of which the first 5 s are scored.

| Model | ADE@1s ↓ | ADE@2s ↓ | ADE@3s ↓ | ADE@4s ↓ | ADE@5s ↓ | FDE@3s ↓ | FDE@5s ↓ | ADE@5s selec. ↓ | ADE@5s constr. ↓ | ADE@5s overt. ↓ | ADE@5s inters. ↓ | ADE@5s night ↓ | ADE@5s nom. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UniAD | 0.53 | 0.86 | 1.33 | 1.98 | 2.79 | 2.83 | 7.00 | 2.96 | 4.09 | 2.81 | 3.14 | 2.86 | 2.51 |
| DMAD | 0.51 | 0.80 | 1.24 | 1.86 | 2.65 | 2.65 | 6.78 | 2.02 | 2.49 | 3.12 | 2.93 | 2.57 | 2.38 |
| SSR (non-temp.) | 1.30 | 2.48 | 3.75 | 5.07 | 6.43 | 7.38 | 13.05 | 3.72 | 2.77 | 7.37 | 5.04 | 9.29 | 6.50 |
| SSR (temporal) | 0.48 | 0.90 | 1.42 | 2.08 | 2.87 | 3.04 | 6.90 | 3.53 | 1.71 | 3.35 | 3.31 | 3.05 | 2.38 |
| Epona (AR, 10) | 0.93 | 1.98 | 3.28 | 4.72 | 6.25 | 7.12 | 13.68 | 4.47 | 8.03 | 6.50 | 5.82 | 8.11 | 6.00 |
| Epona (AR, 100) | 0.75 | 1.57 | 2.60 | 3.76 | 5.03 | 5.65 | 11.27 | 3.83 | 7.90 | 5.53 | 4.54 | 6.51 | 4.83 |
| Epona (SS, 10) | 0.65 | 1.18 | 1.82 | 2.58 | 3.45 | 3.75 | 7.86 | 3.67 | 6.25 | 4.00 | 3.28 | 4.67 | 3.05 |
| Epona (SS, 100) | 0.63 | 1.17 | 1.83 | 2.60 | 3.50 | 3.78 | 8.04 | 3.78 | 6.22 | 4.04 | 3.37 | 4.73 | 3.06 |
| TransFuser | 0.25 | 0.54 | 0.95 | 1.48 | 2.11 | 2.24 | 5.31 | 1.76 | 2.17 | 2.27 | 2.20 | 2.24 | 1.97 |
| LTF | 0.24 | 0.53 | 0.94 | 1.48 | 2.13 | 2.24 | 5.42 | 1.89 | 2.28 | 2.01 | 2.22 | 2.48 | 1.98 |
| DiffusionDrive | 0.22 | 0.48 | 0.88 | 1.39 | 2.01 | 2.12 | 5.14 | 2.01 | <u>1.57</u> | 2.01 | 2.12 | 2.17 | 1.87 |
| EgoStatusMLP | 0.24 | 0.52 | 0.95 | 1.54 | 2.25 | 2.34 | 5.84 | **1.34** | 2.05 | 2.54 | 2.54 | 1.93 | 2.07 |
| Alpamayo 1 | <u>0.16</u> | **0.40** | **0.74** | **1.18** | <u>1.72</u> | **1.81** | 4.50 | 2.04 | 3.22 | <u>1.78</u> | **1.83** | <u>1.59</u> | <u>1.66</u> |
| Alpamayo 1.5 | 0.18 | <u>0.47</u> | 0.87 | 1.34 | 1.86 | 2.09 | <u>4.42</u> | <u>1.64</u> | 2.40 | 2.09 | <u>1.97</u> | 1.67 | 1.78 |
| Alpamayo 1.5 + instruction | 0.18 | <u>0.47</u> | 0.88 | 1.36 | 1.88 | 2.11 | 4.48 | 1.65 | 2.45 | 2.12 | 2.01 | 1.66 | 1.80 |
| Alpamayo 2 Edge + instruction | **0.14** | **0.40** | <u>0.77</u> | <u>1.21</u> | **1.70** | <u>1.89</u> | **4.13** | 2.57 | **1.37** | **1.65** | 1.98 | **1.44** | **1.54** |
| *Constant velocity (ref.)* | 0.26 | 0.72 | 1.39 | 2.25 | 3.28 | 3.50 | 8.50 | 3.13 | 8.26 | 3.20 | 4.34 | 2.53 | 2.66 |


## Paper runs

### 3 s

| Model | FDE@3s ↓ | ADE@3s ↓ | selec. (3) ↓ | constr. (3) ↓ | overt. (47) ↓ | inters. (153) ↓ | night (63) ↓ | nom. (212) ↓ | Drv. strict ↑ | Drv. paved ↑ | Lanelet ↑ | CL dist. ↓ | Coll.-free ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UniAD | 4.63 | 2.32 | 2.56 | 1.38 | 2.13 | 1.85 | 3.37 | 2.42 | 60.9 | 72.0 | 55.5 | 0.64 | 87.8 |
| DMAD | 4.47 | 2.28 | 2.56 | 1.45 | 2.17 | 1.88 | 3.33 | 2.31 | 58.2 | 69.4 | 51.8 | 0.66 | 85.9 |
| SSR (non-temp.) | 7.47 | 3.80 | 1.36 | 1.80 | 4.51 | 2.74 | 5.57 | 3.97 | 68.3 | 80.5 | 65.8 | 0.68 | 85.9 |
| SSR (temporal) | 4.35 | 2.27 | 4.04 | 4.50 | 2.07 | 2.31 | 2.94 | 2.00 | 68.9 | 79.7 | 63.6 | 0.64 | 87.4 |
| Epona (AR, 10) | 7.19 | 3.31 | 1.84 | 4.09 | 3.55 | 2.96 | 4.41 | 3.21 | <u>82.0</u> | **91.3** | <u>79.5</u> | **0.40** | 92.1 |
| Epona (AR, 100) | 5.62 | 2.60 | 2.07 | 3.30 | 2.99 | 2.24 | 3.55 | 2.50 | 73.3 | 84.7 | 70.4 | 0.45 | 93.0 |
| Epona (SS, 10) | 3.78 | 1.83 | 1.66 | 3.08 | 2.19 | 1.61 | 2.70 | 1.66 | 81.4 | <u>90.5</u> | 78.3 | **0.40** | 96.3 |
| Epona (SS, 100) | 3.82 | 1.83 | 1.75 | 2.77 | 2.20 | 1.61 | 2.68 | 1.65 | 78.3 | 88.8 | 74.3 | <u>0.41</u> | <u>96.5</u> |
| TransFuser | <u>2.24</u> | 0.95 | **0.61** | <u>0.92</u> | 1.13 | <u>0.94</u> | <u>1.03</u> | 0.90 | 77.6 | 87.0 | 73.5 | 0.57 | 95.7 |
| LTF | <u>2.24</u> | <u>0.94</u> | 0.69 | 1.07 | <u>1.02</u> | 0.95 | 1.09 | <u>0.88</u> | 81.2 | 89.4 | 77.8 | 0.54 | 95.4 |
| DiffusionDrive | **2.11** | **0.87** | <u>0.68</u> | **0.81** | **0.96** | **0.89** | **0.96** | **0.82** | **83.0** | **91.3** | **80.3** | 0.50 | **97.3** |
| *Constant velocity (ref.)* | 3.50 | 1.39 | 1.32 | 3.61 | 1.41 | 1.88 | 1.06 | 1.10 | 75.2 | 81.8 | 72.3 | 0.43 | 87.8 |
| *Ground truth (ref.)* | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 91.5 | 95.7 | 90.3 | 0.31 | 100.0 |

### Up to 5 s

As above; as in the paper, UniAD, DMAD and SSR are run with the 5 s driving command here.

| Model | ADE@1s ↓ | ADE@2s ↓ | ADE@3s ↓ | ADE@4s ↓ | ADE@5s ↓ | FDE@3s ↓ | FDE@5s ↓ | ADE@5s selec. ↓ | ADE@5s constr. ↓ | ADE@5s overt. ↓ | ADE@5s inters. ↓ | ADE@5s night ↓ | ADE@5s nom. ↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UniAD | 0.91 | 1.55 | 2.30 | 3.18 | 4.15 | 4.55 | 9.03 | 4.51 | 3.58 | 3.79 | 3.57 | 5.67 | 4.22 |
| DMAD | 0.93 | 1.55 | 2.26 | 3.11 | 4.08 | 4.38 | 9.02 | 5.53 | 3.26 | 3.78 | 3.73 | 5.41 | 4.01 |
| SSR (non-temp.) | 1.32 | 2.53 | 3.82 | 5.15 | 6.49 | 7.49 | 12.99 | 3.24 | 3.58 | 7.51 | 5.01 | 9.37 | 6.59 |
| SSR (temporal) | 0.89 | 1.57 | 2.30 | 3.13 | 4.06 | 4.45 | 8.72 | 7.66 | 6.71 | 3.87 | 4.30 | 5.03 | 3.50 |
| Epona (AR, 10) | 0.94 | 2.01 | 3.31 | 4.77 | 6.31 | 7.19 | 13.83 | 4.03 | 8.39 | 6.43 | 5.97 | 8.24 | 6.00 |
| Epona (AR, 100) | 0.76 | 1.58 | 2.60 | 3.75 | 5.00 | 5.62 | 11.16 | 4.43 | 7.02 | 5.41 | 4.64 | 6.62 | 4.69 |
| Epona (SS, 10) | 0.66 | 1.19 | 1.83 | 2.60 | 3.48 | 3.78 | 7.93 | 3.98 | 6.42 | 3.92 | 3.32 | 4.82 | 3.05 |
| Epona (SS, 100) | 0.63 | 1.17 | 1.83 | 2.62 | 3.53 | 3.82 | 8.16 | 4.25 | 5.94 | 3.98 | 3.35 | 4.85 | 3.13 |
| TransFuser | 0.25 | 0.54 | 0.95 | <u>1.48</u> | <u>2.11</u> | <u>2.24</u> | <u>5.31</u> | <u>1.76</u> | <u>2.17</u> | 2.27 | <u>2.20</u> | <u>2.24</u> | <u>1.97</u> |
| LTF | <u>0.24</u> | <u>0.53</u> | <u>0.94</u> | <u>1.48</u> | 2.13 | <u>2.24</u> | 5.42 | 1.89 | 2.28 | **2.01** | 2.22 | 2.48 | 1.98 |
| DiffusionDrive | **0.22** | **0.48** | **0.87** | **1.39** | **2.00** | **2.11** | **5.14** | **1.64** | **1.57** | <u>2.02</u> | **2.11** | **2.16** | **1.88** |
| *Constant velocity (ref.)* | 0.26 | 0.72 | 1.39 | 2.25 | 3.28 | 3.50 | 8.50 | 3.13 | 8.26 | 3.20 | 4.34 | 2.53 | 2.66 |

## Reproducing

Run the models with `inference/*/run.sh` (one environment per model, see their READMEs), then:

```bash
kitscenes-e2e-eval table --map --collision --predictions "UniAD=outputs/uniad/predictions.jsonl" \
    "DMAD=outputs/dmad/predictions.jsonl" ...                     # 3 s columns
kitscenes-e2e-eval table --extrapolate --predictions ...         # up to 5 s
```

The constant-velocity reference extrapolates the ego velocity at the keyframe; the ground-truth reference
scores the recorded trajectory and bounds the map and collision metrics from above.
