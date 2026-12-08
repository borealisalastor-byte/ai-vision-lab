# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render the Vestra v2 architecture diagram for the README."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

BLOCKS = [
    ("Input", "28×28×1", "#EAF0FF", "#2F6BFF"),
    ("Augment", "rotate · zoom · shift", "#FFF4E8", "#F2994A"),
    ("Conv block 1", "2×Conv3×3-32 + SE\nMaxPool + Dropout", "#EAF0FF", "#2F6BFF"),
    ("Conv block 2", "2×Conv3×3-64 + SE\nMaxPool + Dropout", "#EAF0FF", "#2F6BFF"),
    ("Conv block 3", "2×Conv3×3-128 + SE\nMaxPool + Dropout", "#EAF0FF", "#2F6BFF"),
    ("GAP", "128-d vector", "#EAF7F0", "#12B76A"),
    ("Dense", "128 + Dropout 0.4", "#EAF7F0", "#12B76A"),
    ("Softmax", "10 classes", "#EAF7F0", "#12B76A"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 4.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    width, height, gap = 1.55, 1.5, 0.32
    y = 1.65

    for index, (title, subtitle, face, edge) in enumerate(BLOCKS):
        x = 0.18 + index * (width + gap)
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.4,
            edgecolor=edge,
            facecolor=face,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height - 0.32, title, ha="center", va="center", fontsize=10, fontweight="bold", color="#101828")
        ax.text(x + width / 2, y + height / 2 - 0.28, subtitle, ha="center", va="center", fontsize=7.6, color="#475467")

        if index < len(BLOCKS) - 1:
            arrow = FancyArrowPatch(
                (x + width + 0.04, y + height / 2),
                (x + width + gap - 0.04, y + height / 2),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#98A2B3",
                linewidth=1.2,
            )
            ax.add_patch(arrow)

    ax.text(
        0.18,
        0.62,
        "Vestra v2 · Squeeze-Excitation CNN · 311,466 parameters · ONNX export 3.5 MB · browser inference ~40 ms",
        fontsize=9.5,
        color="#475467",
    )
    ax.text(
        0.18,
        3.62,
        "Architecture: three convolutional stages with channel attention, then a lightweight classifier head",
        fontsize=12.5,
        fontweight="bold",
        color="#101828",
    )

    out = config.PROJECT_ROOT / "docs" / "assets" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figure] {out}")


if __name__ == "__main__":
    main()