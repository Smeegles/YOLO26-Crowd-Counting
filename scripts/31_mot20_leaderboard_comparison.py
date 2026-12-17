# -*- coding: utf-8 -*-
"""Script 31 - MOT20 leaderboard contextual comparison."""

import importlib.util
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# 1. Reuse the original figure utilities without running Script 30.
original_path = Path(__file__).with_name("30_generate_final_figures.py")
spec = importlib.util.spec_from_file_location("original_figures", original_path)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

import matplotlib.pyplot as plt
import numpy as np

# 2. Leaderboard statistics supplied by Artemis (report reference [13]).
# These are contextual reference values, not independently verified scores.
LEADERBOARD = {
    "HOTA": {"minimum": 30.5, "mean": 54.84693276, "maximum": 67.4694},
    "MOTA": {"minimum": 39.9862, "mean": 68.00637845, "maximum": 79.5337},
    "IDF1": {"minimum": 35.6426, "mean": 68.06143362, "maximum": 83.8833},
}

CAPTION = (
    "Local YOLO26 + ByteTrack results on annotated MOT20 training "
    "sequences compared with supplied MOT20 leaderboard statistics. "
    "Dashed lines indicate leaderboard means; shaded bands indicate "
    "minimum-to-maximum ranges. Evaluation partitions and training "
    "configurations differ, so comparisons are contextual only."
)


def main():
    # 3. Load and validate the original experimental results.
    original.configure_plot_style()
    source_path = original.TABLES_DIRECTORY / "master_model_comparison.csv"
    source_hash = original.calculate_sha256(source_path)
    master_table = original.read_table(source_path.name)
    original.require(
        master_table["model"].is_unique
        and set(master_table["model"]) == set(original.MODEL_NAMES),
        "Unexpected model identifiers",
    )

    # 4. Reproduce Figure 06 with leaderboard reference overlays.
    figure, axes = original.create_figure(height=3.7, columns=3)
    for index, (metric, reference) in enumerate(LEADERBOARD.items()):
        axis = axes[0, index]
        column = f"mot20_{metric.lower()}_percent"
        original.require(
            np.isfinite(master_table[column].to_numpy(dtype=float)).all(),
            f"Invalid values in {column}",
        )
        axis.axhspan(
            reference["minimum"], reference["maximum"],
            color="#999999", alpha=0.20, zorder=0,
        )
        original.plot_paired_models(
            axis, master_table, column, f"{metric} (%)",
            decimal_places=1, show_legend=False,
        )
        axis.axhline(
            reference["mean"], color="#B22222", linestyle="--",
            linewidth=1.2, zorder=2.5,
        )
        # Keep numerical bar labels readable when a reference line crosses them.
        for annotation in axis.texts:
            annotation.set_zorder(5)
            annotation.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.9))
        original.add_panel_label(axis, f"({chr(97 + index)}) {metric}")
        axis.set_ylim(0, 110)
        axis.text(
            0.5, 0.98,
            f"Mean: {reference['mean']:.2f}%\n"
            f"Range: {reference['minimum']:.2f}–{reference['maximum']:.2f}%",
            transform=axis.transAxes, ha="center", va="top", fontsize=7,
        )

    # A shared legend avoids covering the plotted values.
    handles = original.training_type_legend()
    handles.extend([
        Line2D([0], [0], color="#B22222", linestyle="--", label="Leaderboard mean"),
        Patch(facecolor="#999999", alpha=0.20, label="Leaderboard min–max"),
    ])
    figure.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=7)

    # 5. Export separately; do not change the original figure manifest.
    output_directory = original.FIGURES_DIRECTORY / "leaderboard_comparison"
    output_directory.mkdir(parents=True, exist_ok=True)
    figure_name = "16_mot20_leaderboard_comparison"
    png_path = output_directory / f"{figure_name}.png"
    pdf_path = output_directory / f"{figure_name}.pdf"
    figure.savefig(png_path, dpi=original.FIGURE_DPI)
    figure.savefig(pdf_path, metadata={"Title": figure_name, "Subject": CAPTION})
    plt.close(figure)

    # 6. Verify exports and preserve source provenance.
    original.require(png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG")
    original.require(pdf_path.read_bytes()[:5] == b"%PDF-", "Invalid PDF")
    original.require(original.calculate_sha256(source_path) == source_hash, "Source table changed")
    original.save_json(output_directory / "leaderboard_comparison_summary.json", {
        "source_table": str(source_path),
        "source_sha256": source_hash,
        "leaderboard_source": "Artemis supplied table, report reference [13]; not independently verified",
        "leaderboard_statistics_percent": LEADERBOARD,
        "caption": CAPTION,
        "png_sha256": original.calculate_sha256(png_path),
        "pdf_sha256": original.calculate_sha256(pdf_path),
        "successful": True,
    })
    print("SUCCESS: Leaderboard comparison generated.")
    print("VERIFIED: Source table unchanged.")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
