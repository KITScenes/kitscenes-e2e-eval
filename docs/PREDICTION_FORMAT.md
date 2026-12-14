# Prediction format

A prediction file is a JSON Lines file (`.jsonl`) with one line per keyframe of the evaluation set:

```json
{"scenario_id": "00fc1b9b-005e-554c-7733-c4c0adeca015", "keyframe_id": 40, "prediction_frequency_hz": 2.0,
 "future_trajectory": [[4.71, 0.02], [9.48, 0.05], [14.30, 0.09], [19.12, 0.14], [23.95, 0.20], [28.80, 0.27]]}
```

| Field | Meaning |
|---|---|
| `scenario_id` | the record's `scene_id` in the evaluation set |
| `keyframe_id` | the record's `keyframe` (integer, or a string of one) |
| `prediction_frequency_hz` | rate of the predicted points (> 0) |
| `future_trajectory` | the predicted positions `[x, y]` (a third value, z, is allowed and ignored), point `i` at `(i + 1) / prediction_frequency_hz` seconds after the keyframe |

- **Frame:** the base frame at the keyframe, as the reference trajectories: x forward, y left, metres, origin at
  the top lidar ([EVAL_SET_FORMAT.md](EVAL_SET_FORMAT.md#conventions)). The keyframe itself (t = 0) is not part of
  the trajectory.
- **Length:** at least 2 points. A horizon is scored only if the trajectory reaches it: a 3 s prediction gets
  ADE/FDE at 1, 2 and 3 s (see [METRICS.md](METRICS.md)). The map compliance needs at least 3 s.
- **Completeness:** every keyframe of the evaluation set needs exactly one prediction, and there must be none for
  other keyframes; the evaluation stops with an error otherwise.

```bash
kitscenes-e2e-eval evaluate --predictions my_model.jsonl                 # data/kitscenes_e2e_val.json.gz
kitscenes-e2e-eval evaluate --predictions my_model.jsonl --out results.json
kitscenes-e2e-eval evaluate --predictions my_model.jsonl --map           # + map compliance (lanelet2, dataset maps)
```
