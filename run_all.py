"""End-to-end pipeline: EDA -> classical baselines -> CNN training -> evaluation."""

from __future__ import annotations

import argparse

import config
from src import baselines, eda, evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full Fashion-MNIST benchmark pipeline")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--skip-baselines", action="store_true", help="only train and evaluate the CNN")
    parser.add_argument("--skip-eda", action="store_true")
    args = parser.parse_args()

    config.ensure_dirs()

    if not args.skip_eda:
        print("\n[1/4] dataset overview")
        eda.run_eda()

    if not args.skip_baselines:
        print("\n[2/4] classical machine-learning baselines")
        baselines.run_baselines()
    else:
        print("\n[2/4] skipped baselines")

    print("\n[3/4] CNN training")
    train.train(epochs=args.epochs)

    print("\n[4/4] evaluation and comparison")
    evaluate.evaluate()

    print("\nDone. Artifacts live in outputs/figures and outputs/metrics.")


if __name__ == "__main__":
    main()