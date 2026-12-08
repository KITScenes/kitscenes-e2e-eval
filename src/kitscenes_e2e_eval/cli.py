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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
