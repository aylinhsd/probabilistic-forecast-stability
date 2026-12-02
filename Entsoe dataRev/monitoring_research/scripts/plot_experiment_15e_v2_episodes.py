#!/usr/bin/env python3
"""Create a simple episode-level CRPS change chart for Experiment 15e v2."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


REQUIRED_COLUMNS = {
    "method",
    "episode_id",
    "start_date",
    "end_date",
    "raw_alert_days",
    "mean_score_before",
    "mean_score_during_episode",
    "ground_truth_status",
}


def create_figure(evidence_path: Path, output_prefix: Path) -> None:
    episodes = pd.read_csv(evidence_path)
    missing = REQUIRED_COLUMNS - set(episodes.columns)
    if missing:
        raise ValueError(f"{evidence_path}: missing columns {sorted(missing)}")
    if episodes.empty:
        raise ValueError(f"{evidence_path}: no episode rows to plot")
    if set(episodes["ground_truth_status"].dropna()) != {"UNVERIFIED"}:
        raise ValueError("Expected unverified episode evidence; check the input table.")

    episodes["start_date"] = pd.to_datetime(episodes["start_date"])
    episodes["end_date"] = pd.to_datetime(episodes["end_date"])
    scores = episodes[["mean_score_before", "mean_score_during_episode"]]
    if scores.isna().any().any():
        raise ValueError("Every episode must have both pre-episode and episode CRPS.")
    episodes["crps_change"] = (
        episodes["mean_score_during_episode"] - episodes["mean_score_before"]
    )
    episodes = episodes.sort_values(
        ["method", "start_date", "episode_id"]
    ).reset_index(drop=True)

    labels = []
    for row in episodes.itertuples():
        start = row.start_date.strftime("%d %b")
        end = row.end_date.strftime("%d %b")
        period = start if row.start_date == row.end_date else f"{start}-{end}"
        episode_number = row.episode_id.rsplit("_", 1)[-1]
        labels.append(
            f"{row.method} {episode_number}  |  {period}  |  "
            f"{int(row.raw_alert_days)} raw days"
        )

    y = range(len(episodes))
    changes = episodes["crps_change"]
    colors = ["#D55E00" if change > 0 else "#2878A5" for change in changes]
    fig_height = max(8, 0.34 * len(episodes) + 2.2)
    fig, ax = plt.subplots(figsize=(13, fig_height))
    bars = ax.barh(y, changes, color=colors, height=0.68)

    ax.set_yticks(list(y), labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color="#404040", linewidth=1)
    ax.grid(axis="x", color="#E5E8EB", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Change in CRPS (EUR/MWh): episode mean minus preceding 14-day mean",
        labelpad=10,
    )
    ax.set_xlim(
        min(float(changes.min()) - 2, -1),
        max(float(changes.max()) + 3, 1),
    )
    ax.set_title(
        "Experiment 15e v2: CRPS change during each alert episode",
        loc="left",
        fontsize=15,
        weight="bold",
        pad=18,
    )
    ax.legend(
        handles=[
            Patch(facecolor="#D55E00", label="Worse CRPS (increase)"),
            Patch(facecolor="#2878A5", label="Improved CRPS (decrease)"),
        ],
        loc="upper right",
        bbox_to_anchor=(1, 1.13),
        frameon=False,
        ncol=2,
        fontsize=8.5,
    )

    for bar, change in zip(bars, changes):
        x = bar.get_width()
        offset = 0.18 if x >= 0 else -0.18
        ax.text(
            x + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{change:+.2f}",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=8,
            color="#252525",
        )

    method_boundary = episodes["method"].ne(episodes["method"].shift()).to_numpy()
    for index in range(1, len(episodes)):
        if method_boundary[index]:
            ax.axhline(index - 0.5, color="#D8DDE2", linewidth=0.8)

    raw_days = int(episodes["raw_alert_days"].sum())
    fig.text(
        0.16,
        0.035,
        f"{len(episodes)} episodes · {raw_days} raw alert-days. "
        "Positive change means worse CRPS. Episodes are detector-alert clusters, "
        "not independently verified events.",
        fontsize=9,
        color="#45515C",
    )
    fig.subplots_adjust(left=0.34, right=0.97, top=0.87, bottom=0.09)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=240, facecolor="white")
    fig.savefig(output_prefix.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=root
        / "monitoring_research/tables/experiment_15e_v2_episode_evidence_UNVERIFIED.csv",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=root
        / "monitoring_research/figures/experiment_15e_v2_episode_dashboard",
    )
    args = parser.parse_args()
    create_figure(args.input, args.output_prefix)
    print(f"Saved {args.output_prefix.with_suffix('.png')}")
    print(f"Saved {args.output_prefix.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
