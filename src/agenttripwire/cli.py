from __future__ import annotations

import argparse
import json
from pathlib import Path

from agenttripwire.data.loaders import load_jsonl
from agenttripwire.models.tripwire import DEFAULT_TARGETS, TripwireConfig, TripwireForecaster, normalize_targets


def _seeds(value: str) -> tuple[int, ...]:
    parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not parsed:
        raise argparse.ArgumentTypeError("provide at least one integer seed")
    return parsed


def _targets(value: str) -> tuple[str, ...]:
    parsed = tuple(part.strip() for part in value.split(",") if part.strip())
    try:
        return normalize_targets(parsed)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agenttripwire", description="Leakage-audited prefix forecasting of declared tool-agent events")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="fit a single forecaster; use study for publication results")
    train.add_argument("--train", required=True)
    train.add_argument("--valid", required=False)
    train.add_argument("--model-out", required=True)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--learning-rate", type=float, default=0.03)
    train.add_argument("--l2", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=13)
    train.add_argument(
        "--targets",
        type=_targets,
        default=DEFAULT_TARGETS,
        help="comma-separated explicit label fields to forecast (default: failure,irrecoverable)",
    )

    evaluate = subparsers.add_parser("evaluate", help="evaluate configured targets using a saved model")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument(
        "--targets",
        type=_targets,
        help="optional comma-separated subset of targets trained in the saved model",
    )

    generate = subparsers.add_parser("generate", help="create a controlled synthetic pilot dataset")
    generate.add_argument("--output", required=True)
    generate.add_argument("--samples", type=int, default=1000)
    generate.add_argument("--seed", type=int, default=13)
    generate.add_argument("--id-prefix", default="synthetic")

    study = subparsers.add_parser("study", help="run the publication evaluation protocol")
    study.add_argument("--train", required=True)
    study.add_argument("--valid", required=True)
    study.add_argument("--test", required=True)
    study.add_argument("--output-dir", default="artifacts/study")
    study.add_argument("--seeds", type=_seeds, default=(13, 17, 19, 23, 29))
    study.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=1000,
        help="held-out grouped-bootstrap replicates (default: 1000)",
    )
    study.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260804,
        help="random seed for deterministic held-out group bootstrap",
    )
    study.add_argument("--no-ablations", action="store_true")
    study.add_argument(
        "--targets",
        type=_targets,
        default=DEFAULT_TARGETS,
        help="comma-separated explicit label fields to forecast (default: failure,irrecoverable)",
    )
    # These are deliberately ``None`` by default: omitting an option must use
    # the TripwireConfig default, rather than duplicating a second set of
    # defaults in the CLI. The resolved configuration is written into the
    # study artifact by ``run_study``.
    study.add_argument("--epochs", type=int, default=None, help="override Tripwire training epochs")
    study.add_argument("--learning-rate", type=float, default=None, help="override Tripwire learning rate")
    study.add_argument("--l2", type=float, default=None, help="override Tripwire L2 regularization")
    study.add_argument("--hidden-dim", type=int, default=None, help="override Tripwire hidden-layer width")
    study.add_argument("--window", type=int, default=None, help="override visible prefix feature window")
    study.add_argument(
        "--max-negative-prefixes",
        type=int,
        default=None,
        help="optional cap on sampled negative training prefixes per trajectory (recorded in the study artifact)",
    )

    audit = subparsers.add_parser("audit", help="check split identity leakage and event coverage")
    audit.add_argument("--train", required=True)
    audit.add_argument("--valid", required=True)
    audit.add_argument("--test", required=True)

    benchmark = subparsers.add_parser("benchmark", help="convert benchmark traces into the standard JSONL schema")
    benchmark.add_argument("--input", required=True)
    benchmark.add_argument("--benchmark", required=True, choices=["webarena", "mind2web", "swebench"])
    benchmark.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        train_data = load_jsonl(args.train)
        model = TripwireForecaster(
            TripwireConfig(
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                l2=args.l2,
                seed=args.seed,
                targets=args.targets,
            )
        )
        model.fit(train_data)
        if args.valid:
            model.calibrate(load_jsonl(args.valid))
        model.save(args.model_out)
        print(
            json.dumps(
                {
                    "model": args.model_out,
                    "targets": list(args.targets),
                    "calibrated_on_validation": bool(args.valid),
                    "train_examples": len(train_data),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "evaluate":
        from agenttripwire.eval.runner import evaluate_tripwire

        print(json.dumps(evaluate_tripwire(args.model, args.data, targets=args.targets), indent=2, sort_keys=True))
        return 0
    if args.command == "generate":
        from agenttripwire.data.synthetic import generate_synthetic_dataset, save_jsonl

        dataset = generate_synthetic_dataset(args.samples, seed=args.seed, id_prefix=args.id_prefix)
        save_jsonl(dataset, Path(args.output))
        print(json.dumps({"samples": len(dataset), "output": args.output, "warning": "Synthetic data is for controlled pilot experiments only."}, indent=2))
        return 0
    if args.command == "study":
        from agenttripwire.eval.runner import run_study

        result = run_study(
            args.train,
            args.valid,
            args.test,
            args.output_dir,
            seeds=args.seeds,
            include_ablations=not args.no_ablations,
            targets=args.targets,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            l2=args.l2,
            hidden_dim=args.hidden_dim,
            window=args.window,
            max_negative_prefixes=args.max_negative_prefixes,
        )
        print(json.dumps({"output_dir": args.output_dir, "targets": result["targets"], "seeds": result["seeds"], "audit": result["audit"]}, indent=2))
        return 0
    if args.command == "audit":
        from agenttripwire.eval.runner import audit_splits

        result = audit_splits(load_jsonl(args.train), load_jsonl(args.valid), load_jsonl(args.test))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "benchmark":
        from agenttripwire.data.loaders import load_benchmark_dataset, write_jsonl

        trajectories = load_benchmark_dataset(args.input, benchmark=args.benchmark)
        write_jsonl(trajectories, args.output)
        print(json.dumps({"benchmark": args.benchmark, "output": args.output, "samples": len(trajectories)}))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())