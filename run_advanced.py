"""Advanced pipeline: fine-tune, train v2, ensemble evaluation, ONNX export."""

from __future__ import annotations

import argparse

from src import evaluate_v2, finetune, train_v2
from tools import export_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the advanced Vestra pipeline")
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument("--skip-v2", action="store_true")
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    if not args.skip_finetune:
        print("\n[1/4] fine-tune the base CNN")
        finetune.fine_tune(verbose=2)
    else:
        print("\n[1/4] skipped fine-tuning")

    if not args.skip_v2:
        print("\n[2/4] train the SE-attention CNN")
        train_v2.train_v2(epochs=args.epochs, verbose=2)
    else:
        print("\n[2/4] skipped v2 training")

    print("\n[3/4] evaluate ensemble")
    evaluate_v2.evaluate_ensemble()

    print("\n[4/4] export ONNX for the browser demo")
    export_onnx.main()

    print("\nDone. Open docs/index.html via a local server to try the demo.")


if __name__ == "__main__":
    main()