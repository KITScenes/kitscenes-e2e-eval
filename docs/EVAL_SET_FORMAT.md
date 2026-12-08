# Evaluation set format

Two files in `data/` describe the evaluation set:

| File | Role |
|---|---|
| `kitscenes_e2e_val_driving_instructions.json` | **source**: which keyframes are evaluated, with their driving commands and scenario annotations (the part the dataset does not contain) |
| `kitscenes_e2e_val.json.gz` | **evaluation set**, generated from the file above and the dataset (gzip-compressed) |
| `kitscenes_e2e_smoke.json` | 4 keyframes of the evaluation set, uncompressed, for smoke tests and for reading |

The evaluation set is the only input that the evaluation and the inference adapters share. It contains the
reference trajectories, the keyframe poses, the camera calibration and the driving commands, so the adapters need
neither the kitscenes API nor knowledge of the dataset's file formats. The camera images, lidar sweeps and maps
are read from your copy of the dataset.

## Generating the evaluation set

The shipped `kitscenes_e2e_val.json.gz` was generated with:

```bash
pip install ".[build]"          # adds the kitscenes API (Python >= 3.9)
kitscenes-e2e-eval build-eval-set \
    --driving-instructions data/kitscenes_e2e_val_driving_instructions.json \
    --splits val overlap_train_val \
    --out kitscenes_e2e_val.json.gz       # KITSCENES_ROOT = the dataset root, or --root
```

The generator takes the annotated keyframes of the scenes in the given splits; annotated keyframes of other
scenes are skipped with a warning. Everything except the commands and annotations (trajectories, poses,
calibration, recording conditions, map origin) comes from the kitscenes API.

- **Orientation:** by default the API's IMU-refined orientation (roll and pitch of `poses.txt` refined with the
  gyro; positions unchanged). `--no-imu` uses `poses.txt` as recorded, which gives the reference trajectories of
  the KITScenes paper. `meta.orientation` says which one a file uses.
- **Smoke-test file:** the same command with `--ids <id> ...` and an `.json` output (indented, uncompressed).
  `kitscenes_e2e_smoke.json` holds `00fc1b9b-005e-554c-7733-c4c0adeca015_0040`,
  `22d0b729-69ac-765e-d39e-fd89adf69d5f_0040`, `079a00e2-dd47-2b6c-b6d7-f4cd94cdc8a9_0040` and
  `231b679c-a6f1-cbab-2820-be374cee1dca_0040` (both splits, both lidar generations, day and night, all three
  cities).

## Driving-instructions file

Format name `kitscenes-e2e-eval/driving-instructions`, version 1:

```json
{
  "meta": {"format": "kitscenes-e2e-eval/driving-instructions", "format_version": 1,
           "name": "val", "version": "1.0.0", "dataset_release": "v2.0.0"},
  "keyframes": [
    {"id": "00fc1b9b-005e-554c-7733-c4c0adeca015_0040",
     "scene_id": "00fc1b9b-005e-554c-7733-c4c0adeca015", "keyframe": 40,
     "command": {"3s": "drive straight on", "5s": "drive straight on"},
     "tags": {"3s": {"scenario": "nominal", "scenarios": ["nominal"], "vehicle_in_front": true},
              "5s": {"scenario": "intersection", "scenarios": ["intersection"], "vehicle_in_front": true}}}
  ]
}
```

`version` is the version of the annotations themselves (`format_version` only covers the file layout): a
corrected command or tag, or added keyframes, give a new version. `id`, `scene_id`, `keyframe`, `command` and
`tags` are copied unchanged into the evaluation set, and `version` into its `meta.driving_instructions_version`.

## Evaluation set

Format name `kitscenes-e2e-eval/eval-set`, version 1. It is valid for the KITScenes Multimodal release named in
`meta.dataset_release`.

## Conventions

- **Units:** metres and radians.
- **Poses** are 6-vectors `[x, y, z, roll, pitch, yaw]`. The rotation is `R = Rz(yaw) · Ry(pitch) · Rx(roll)`
  (intrinsic z-y-x). `kitscenes_e2e_eval.pose_to_matrix()` turns a pose into a (4, 4) matrix.
- **Trajectories** are in the vehicle's **base frame at the keyframe**: x forward, y left, z up, origin at the top
  lidar about 2.05 m above the road (the base frame of the kitscenes API). The keyframe pose is therefore
  `[0, 0, 0, 0, 0, 0]`.
- **Frames** are numbered as in the dataset (10 Hz, frame `i` of every sensor at the same time). The keyframe is
  the frame at which a model predicts.
- **Paths** are not stored. With `$KITSCENES_ROOT` the dataset root:
  - camera image: `$KITSCENES_ROOT/data/<split>/<scene_id>/<camera>/<frame:010d>.jpg`
  - map: `$KITSCENES_ROOT/data/<split>/<scene_id>/maps/map.osm`

## File layout

```json
{
  "meta": { ... },
  "records": [ { ... }, { ... } ]
}
```

### `meta`

| Field | Example | Meaning |
|---|---|---|
| `format` | `"kitscenes-e2e-eval/eval-set"` | format name |
| `format_version` | `1` | format version |
| `name` | `"val"` | name of the evaluation set (from the driving-instructions file) |
| `driving_instructions_version` | `"1.0.0"` | version of the driving-instructions file it was generated from |
| `dataset_release` | `"v2.0.0"` | KITScenes Multimodal release the file belongs to |
| `splits` | `["val", "overlap_train_val"]` | dataset splits the scenes come from |
| `generator` | `"kitscenes-e2e-eval 0.1.0, kitscenes 0.2.0"` | versions that generated the file |
| `orientation` | `"imu_refined"` | orientation of the poses: `imu_refined` (API default) or `poses_txt` (`--no-imu`) |
| `orientation_fallbacks` | `0` | keyframes whose scene has no usable IMU data (orientation from `poses.txt`) |
| `hz` | `10` | rate of the frames and trajectories |
| `past_frames` / `future_frames` | `40` / `50` | trajectory length before / after the keyframe |
| `cameras` | `{"fv_m": "camera_ring_front", ...}` | short camera names used in the records → dataset camera names |

### Records

One record per keyframe:

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `<scene_id>_<keyframe:04d>`, the same frame token as in kitscenes-map-eval |
| `scene_id` | string | scene (folder name in the dataset) |
| `keyframe` | int | frame index of the keyframe |
| `split` | string | dataset split of the scene |
| `frames.past` | list of int | frames of `traj_past`: keyframe − 40 … keyframe |
| `frames.future` | list of int | frames of `traj_future`: keyframe + 1 … keyframe + 50 |
| `traj_past` | (41, 6) | poses of the past frames; the last one is the keyframe (all zeros) |
| `traj_future` | (50, 6) | **reference trajectory**: poses of the future frames (0.1 s … 5.0 s) |
| `keyframe_pose_world` | (6,) | keyframe pose in the world frame of the poses (the map's local UTM frame) |
| `map_origin` | `{"latitude", "longitude"}` | origin of that world frame |
| `command` | `{"3s": str, "5s": str}` | annotated driving command for the next 3 s / 5 s |
| `tags` | `{"3s": {...}, "5s": {...}}` | scenario annotations for the same two horizons, see below |
| `scene_info` | object | recording conditions: `city`, `lidar`, `rig`, `time_of_day`, `light`, `dark`, `weather`, `road_surface` |
| `calib` | object | per camera (short name): `K` (3, 3) intrinsics, `T_base_sensor` (4, 4) camera → base frame (camera axes as in OpenCV: x right, y down, z forward) |

Driving commands: `drive straight on`, `turn left`, `turn right`, `use left lane`, `use right lane`,
`use middle lane`, `overtake`, `u-turn`.

`tags.<horizon>`:

| Field | Meaning |
|---|---|
| `scenario` | the main scenario of the keyframe (used for the per-scenario results) |
| `scenarios` | all scenarios that apply |
| `vehicle_in_front` | a vehicle drives ahead of the ego vehicle |

Scenarios: `selected`, `heavy_rain`, `construction_zone`, `overtake_or_lane_change`, `intersection`, `night`,
`nominal`.

## Example record

Shortened (`...`); numbers rounded for display.

```json
{
  "id": "00fc1b9b-005e-554c-7733-c4c0adeca015_0040",
  "scene_id": "00fc1b9b-005e-554c-7733-c4c0adeca015",
  "keyframe": 40,
  "split": "val",
  "frames": {"past": [0, 1, ..., 40], "future": [41, 42, ..., 90]},
  "traj_past":   [[-3.4798, 0.0, 0.0, 0.0, 0.0, 0.0], ..., [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
  "traj_future": [[0.2164, 0.0, 0.0, 0.0, 0.0, 0.0], [0.4458, ...], ...],
  "keyframe_pose_world": [-441.4096, -340.5757, 148.9502, ..., ..., ...],
  "map_origin": {"latitude": 50.110423, "longitude": 8.682138},
  "command": {"3s": "drive straight on", "5s": "drive straight on"},
  "tags": {
    "3s": {"scenario": "nominal", "scenarios": ["nominal"], "vehicle_in_front": true},
    "5s": {"scenario": "intersection", "scenarios": ["intersection"], "vehicle_in_front": true}
  },
  "scene_info": {"city": "Frankfurt", "lidar": "velodyne", "rig": "velodyne_2025", "time_of_day": "evening",
                 "light": "day", "dark": false, "weather": "clear", "road_surface": "dry"},
  "calib": {
    "fv_m": {"K": [[1841.0, 0.0, 1740.0], [0.0, 1841.0, 1139.0], [0.0, 0.0, 1.0]],
             "T_base_sensor": [[0.0170, 0.0020, 0.9999, 0.2073], ..., [0.0, 0.0, 0.0, 1.0]]},
    "fv_l": {...}, "fv_r": {...}, "rv_m": {...}, "rv_l": {...}, "rv_r": {...}
  }
}
```
