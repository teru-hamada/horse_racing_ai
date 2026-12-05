"""Run the race rank comparison against the local racing and feature stores."""

import argparse
import json
from datetime import date, datetime
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch

experiment = import_module("src.40_ai_modeling.tasks.top3.rank_experiment")
storage = import_module("src.00_common.storage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--validation-start", type=date.fromisoformat, default=date(2026, 10, 1))
    train.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 11, 1))
    train.add_argument("--test-end", type=date.fromisoformat, default=date(2026, 11, 30))
    train.add_argument("--output", type=Path)
    train.add_argument("--with-pace", action="store_true", help="Include the generated race_pace feature set")
    predict = commands.add_parser("predict")
    predict.add_argument("--bundle", type=Path, required=True)
    predict.add_argument("--entries", type=Path, required=True, help="CSV with the usual race entry fields")
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    history = storage.load_records("historical")
    if args.command == "train":
        output = args.output or Path("artifacts/race_rank") / datetime.now().strftime("%Y%m%d_%H%M%S")
        metrics = experiment.train_experiment(
            history, output, validation_start=args.validation_start, test_start=args.test_start,
            test_end=args.test_end, config=experiment.TrainConfig(), with_pace=args.with_pace,
            log=lambda message: print(message, flush=True),
        )
        print(json.dumps(metrics, indent=2))
        print(f"Artifacts: {output}")
    else:
        entries = pd.read_csv(args.entries, dtype={"race_id": str, "horse_id": str})
        predictions = experiment.predict_experiment(args.bundle, history, entries)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            predictions.to_csv(stream, index=False)


if __name__ == "__main__":
    main()
