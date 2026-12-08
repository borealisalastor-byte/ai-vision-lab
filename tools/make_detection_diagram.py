# SPDX-License-Identifier: AGPL-3.0-or-later
"""Render the OmniLens inference pipeline diagram."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STEPS = [
    ("Photo", "any size, JPG / PNG / WebP", "#E8EFFF", "#2563EB"),
    ("Letterbox", "resize to 480×480\npad, normalize to [0,1]", "#FFF4E5", "#F59E0B"),
    ("YOLO11n ONNX", "80 COCO classes\n10.9 MB, opset 22", "#E8EFFF", "#2563EB"),
    ("Decode + NMS", "class-aware filtering\nconfidence threshold", "#E8EFFF", "#2563EB"),
    ("Boxes & labels", "category + score\nper detected object", "#E9F9F1", "#10B981"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 4.0))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    width, height, gap = 2.2, 1.45, 0.42
    y = 1.55

    for index, (title, subtitle, face, edge) in enumerate(STEPS):
        x = 0.2 + index * (width + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y), width, height,
                boxstyle="round,pad=0.07,rounding_size=0.12",
                linewidth=1.4, edgecolor=edge, facecolor=face,
            )
        )
        ax.text(x + width / 2, y + height - 0.33, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.text(x + width / 2, y + height / 2 - 0.3, subtitle, ha="center", va="center",
                fontsize=7.8, color="#475569")

        if index < len(STEPS) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.05, y + height / 2),
                    (x + width + gap - 0.05, y + height / 2),
                    arrowstyle="-|>", mutation_scale=13, color="#94A3B8", linewidth=1.3,
                )
            )

    ax.text(0.2, 3.55, "OmniLens pipeline: everything after the photo happens on your device",
            fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(0.2, 0.62,
            "Browser (WebAssembly): ~0.8–1.2 s per image · Python CPU: 42–78 ms · no image ever leaves the device",
            fontsize=9.5, color="#475569")

    out = __import__("pathlib").Path("docs/assets/detection_pipeline.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[figure] {out}")


if __name__ == "__main__":
    main()