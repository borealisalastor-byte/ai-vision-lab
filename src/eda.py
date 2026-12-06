"""Exploratory visualisations for the dataset (samples, class balance)."""

from __future__ import annotations

import config
from src import data as data_mod
from src import visualize


def run_eda() -> None:
    config.ensure_dirs()
    datasets = data_mod.load_datasets()
    visualize.plot_sample_grid(
        datasets["x_train"], datasets["y_train"], config.FIG_DIR / "sample_grid.png"
    )
    visualize.plot_class_distribution(
        datasets["y_train"], datasets["y_test"], config.FIG_DIR / "class_distribution.png"
    )


if __name__ == "__main__":
    run_eda()