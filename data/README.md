# Evaluation set

| File | Content |
|---|---|
| `kitscenes_e2e_val_driving_instructions.json` | the evaluated keyframes with their driving commands and scenario annotations (source of the evaluation set) |
| `kitscenes_e2e_val.json.gz` | the evaluation set, generated from the file above and the dataset |
| `kitscenes_e2e_smoke.json` | 4 keyframes of the evaluation set, uncompressed, for smoke tests |

Format, conventions and how to regenerate the files: [docs/EVAL_SET_FORMAT.md](../docs/EVAL_SET_FORMAT.md).

## License

These files are derived from the KITScenes Multimodal dataset (trajectories, poses, calibration) and contain
annotations of it. They are **not** covered by the Apache-2.0 licence of the code: they are provided under the
dataset's terms, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) together with the additional
KITScenes terms on the [dataset page](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal).
