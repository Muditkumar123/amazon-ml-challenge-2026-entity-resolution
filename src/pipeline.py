"""Command-line entry point.

    python -m src.pipeline preprocess --split train
    python -m src.pipeline split
    python -m src.pipeline experiment --exp EXP-002
    python -m src.pipeline predict --model-dir models/EXP-002
"""

from __future__ import annotations

import argparse

from .config import PipelineConfig


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    pre = sub.add_parser("preprocess")
    pre.add_argument("--split", choices=["train", "test", "all"], default="all")
    pre.add_argument("--force", action="store_true")

    sub.add_parser("split")

    exp = sub.add_parser("experiment")
    exp.add_argument("--exp", default="EXP-002")
    exp.add_argument("--stage", choices=["candidates", "train", "all"], default="all")

    pred = sub.add_parser("predict")
    pred.add_argument("--model-dir", required=True)

    args = parser.parse_args()
    config = PipelineConfig()

    if args.command == "preprocess":
        from .preprocessing import preprocess_split

        for split in (["train", "test"] if args.split == "all" else [args.split]):
            preprocess_split(split, config.paths, n_jobs=config.n_jobs, force=args.force)
    elif args.command == "split":
        from .split import make_split_manifest

        make_split_manifest(config)
    elif args.command == "experiment":
        from .experiment import run_experiment

        config.experiment_id = args.exp
        run_experiment(config, stage=args.stage)
    elif args.command == "predict":
        from .inference import predict_test

        predict_test(config, args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
