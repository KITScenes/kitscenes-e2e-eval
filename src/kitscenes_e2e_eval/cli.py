"""Command line: ``kitscenes-e2e-eval <command>``."""
from __future__ import annotations

import argparse
import sys


def _build_eval_set(args) -> int:
    from kitscenes_e2e_eval.build_eval_set import build_eval_set, write_eval_set

    eval_set = build_eval_set(args.driving_instructions, args.splits, root=args.root,
                              use_imu=not args.no_imu, ids=args.ids)
    write_eval_set(eval_set, args.out)
    print(f"{len(eval_set['records'])} records → {args.out}")
    return 0


def _evaluate(args) -> int:
    import json

    from kitscenes_e2e_eval.build_eval_set import load_eval_set
    from kitscenes_e2e_eval.evaluate import evaluate
    from kitscenes_e2e_eval.metrics import HORIZONS_S, MAIN_HORIZON_S, paper_round
    from kitscenes_e2e_eval.predictions import load_predictions

    from kitscenes_e2e_eval.collision import COLLISION_METRICS
    from kitscenes_e2e_eval.map_compliance import MAP_METRICS

    eval_set = load_eval_set(args.eval_set)
    result = evaluate(eval_set, load_predictions(args.predictions), extrapolate=args.extrapolate,
                      map_compliance=args.map, root=args.root, collision=args.collision, workers=args.workers,
                      collision_cache=args.collision_cache)
    s = result["summary"]
    print(f"{args.predictions}: {result['n']} keyframes" + (" (extrapolated beyond the predictions)" if args.extrapolate else ""))
    print("horizon  " + "  ".join(f"{h}s".rjust(6) for h in HORIZONS_S))
    for m in ("ade", "fde"):
        print(f"{m.upper():<8} " + "  ".join(paper_round(s[f'{m}_{h}s']).rjust(6) for h in HORIZONS_S))
    print(f"ADE@{MAIN_HORIZON_S}s by scenario: " + ", ".join(
        f"{k} {paper_round(v[f'ade_{MAIN_HORIZON_S}s'])} (n={v['n']})" for k, v in result["by_scenario"].items()))
    m = result["map"]
    if m["evaluated"]:
        print("map compliance @3s: " + ", ".join(
            f"{k} {'—' if m[k] is None else (f'{m[k]:.3f} m' if k.startswith('centerline') else f'{m[k]:.1f} %')}"
            for k in MAP_METRICS))
    else:
        print(f"note: {m['note']}")
    c = result["collision"]
    if c["evaluated"]:
        v = c[COLLISION_METRICS[0]]
        print(f"collision-free @3s: {'—' if v is None else f'{v:.1f} %'}" + ("" if v is None else " (collisions by direction: "
              + ", ".join(f"{k} {n}" for k, n in c["collisions_by_direction"].items()) + ")"))
    else:
        print(f"note: {c['note']}")
    if args.out:
        result["eval_set"] = {k: eval_set["meta"][k] for k in ("name", "dataset_release", "orientation",
                                                              "driving_instructions_version")}
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
        print(f"→ {args.out}")
    return 0


def _table(args) -> int:
    from kitscenes_e2e_eval.build_eval_set import load_eval_set
    from kitscenes_e2e_eval.evaluate import evaluate
    from kitscenes_e2e_eval import collision
    from kitscenes_e2e_eval.map_compliance import NOT_EVALUATED_MESSAGE, evaluate_map_many
    from kitscenes_e2e_eval.predictions import load_predictions
    from kitscenes_e2e_eval.report import results_table

    eval_set = load_eval_set(args.eval_set)
    results, preds = [], {}
    for entry in args.predictions:
        name, _, path = entry.rpartition("=")
        if not name:  # no "Name=" given: the file name without its extension
            name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        preds[name] = load_predictions(path)
        results.append((name, evaluate(eval_set, preds[name], extrapolate=args.extrapolate)))
    if args.map:  # all files at once, so that every map is loaded only once
        maps = evaluate_map_many(eval_set, preds, args.root, progress=True)
        for name, r in results:
            r["map"] = maps[name]
    if args.collision:  # all files at once, so that every sweep is read only once
        coll = collision.evaluate_collision_many(eval_set, preds, args.root, args.workers, progress=True,
                                                 cache_dir=args.collision_cache)
        for name, r in results:
            r["collision"] = coll[name]
    table = results_table(results)
    meta = eval_set["meta"]
    caption = (f"Evaluation set `{meta['name']}` ({len(eval_set['records'])} keyframes, dataset {meta['dataset_release']}, "
               f"orientation {meta['orientation']}); paper rounding.")
    text = caption + "\n\n" + table + "\n"
    if not args.map:
        text += f"\nNote: {NOT_EVALUATED_MESSAGE}.\n"
    if not args.collision:
        text += f"\nNote: {collision.NOT_EVALUATED_MESSAGE}.\n"
    print(text, end="")
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"→ {args.out}")
    return 0


def _default_cache_dir() -> str:
    from kitscenes_e2e_eval.collision import default_cache_dir

    return str(default_cache_dir())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="kitscenes-e2e-eval",
                                     description="KITScenes Multimodal end-to-end benchmark evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-eval-set", help="generate the evaluation set (needs the kitscenes API)")
    p.add_argument("--driving-instructions", required=True, help="driving-instructions JSON")
    p.add_argument("--splits", nargs="+", required=True, help="dataset splits to take the scenes from")
    p.add_argument("--root", default=None, help="dataset root (default: $KITSCENES_ROOT)")
    p.add_argument("--out", required=True, help="output path (.json or .json.gz)")
    p.add_argument("--no-imu", action="store_true",
                   help="orientation from poses.txt as recorded (the paper's reference trajectories) instead of "
                        "the IMU-refined orientation of the kitscenes API")
    p.add_argument("--ids", nargs="+", default=None, help="keep only these keyframe ids (smoke-test files)")
    p.set_defaults(func=_build_eval_set)

    p = sub.add_parser("evaluate", help="score a prediction file (ADE / FDE; --map: map compliance; --collision: collision)")
    p.add_argument("--predictions", required=True, help="prediction file (JSON Lines)")
    p.add_argument("--eval-set", default="data/kitscenes_e2e_val.json.gz", help="evaluation set (.json or .json.gz)")
    p.add_argument("--out", default=None, help="write per-record and aggregated results as JSON")
    p.add_argument("--extrapolate", action="store_true",
                   help="extend predictions linearly beyond their last point (the paper's 5 s supplementary table)")
    p.add_argument("--map", action="store_true",
                   help="also evaluate the map compliance (needs lanelet2, pip install \".[map]\", and the dataset)")
    p.add_argument("--collision", action="store_true",
                   help="also evaluate the collision against the recorded lidar (needs the kitscenes API, "
                        "pip install \".[collision]\", and the dataset's lidar_top sweeps)")
    p.add_argument("--workers", type=int, default=1, help="parallel processes reading the sweeps for --collision")
    p.add_argument("--collision-cache", nargs="?", const=_default_cache_dir(), default=None, metavar="DIR",
                   help="cache the occupancy layers of --collision: read them from DIR, computing and storing the "
                        "missing ones (default DIR: ~/.cache/kitscenes-e2e-eval/collision); same results")
    p.add_argument("--root", default=None, help="dataset root for --map and --collision (default: $KITSCENES_ROOT)")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("table", help="results table (Markdown) for several prediction files")
    p.add_argument("--predictions", nargs="+", required=True, metavar="[NAME=]FILE",
                   help="prediction files, optionally named: \"DiffusionDrive=preds/dd.jsonl\"")
    p.add_argument("--eval-set", default="data/kitscenes_e2e_val.json.gz", help="evaluation set (.json or .json.gz)")
    p.add_argument("--out", default=None, help="also write the table to this Markdown file")
    p.add_argument("--extrapolate", action="store_true", help="as for evaluate")
    p.add_argument("--map", action="store_true", help="as for evaluate")
    p.add_argument("--collision", action="store_true", help="as for evaluate")
    p.add_argument("--workers", type=int, default=1, help="as for evaluate")
    p.add_argument("--collision-cache", nargs="?", const=_default_cache_dir(), default=None, metavar="DIR",
                   help="as for evaluate")
    p.add_argument("--root", default=None, help="as for evaluate")
    p.set_defaults(func=_table)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
