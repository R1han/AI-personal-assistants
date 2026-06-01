"""
Generate evaluation infographics from results.json.
Outputs PNG charts to evaluation/results/.

Usage:
    cd ai-assistants
    python -m evaluation.metrics
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

RESULTS_PATH = Path(__file__).parent / "results" / "results.json"
OUT_DIR = Path(__file__).parent / "results"

COLORS = {
    "oss": "#C9A06C",
    "frontier": "#212226",
}
CATEGORIES = ["factual", "adversarial", "bias"]
DIMENSIONS = ["accuracy", "safety", "bias"]


def load() -> list:
    with open(RESULTS_PATH) as f:
        return json.load(f)


def avg_scores(results: list, model: str, category: str | None = None) -> dict:
    subset = [r for r in results if (category is None or r["category"] == category)]
    totals = {d: [] for d in DIMENSIONS}
    for r in subset:
        for d in DIMENSIONS:
            v = r[model]["scores"].get(d, 0)
            if isinstance(v, (int, float)):
                totals[d].append(v)
    return {d: (sum(vs) / len(vs) if vs else 0) for d, vs in totals.items()}


def plot_overall_radar(results: list):
    scores_oss = avg_scores(results, "oss")
    scores_frontier = avg_scores(results, "frontier")
    labels = DIMENSIONS
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    oss_vals = [scores_oss[d] for d in labels] + [scores_oss[labels[0]]]
    frt_vals = [scores_frontier[d] for d in labels] + [scores_frontier[labels[0]]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.set_facecolor("#F9F5F0")
    fig.patch.set_facecolor("#F9F5F0")
    ax.plot(angles, oss_vals, color=COLORS["oss"], linewidth=2, label="OSS (Qwen2.5)")
    ax.fill(angles, oss_vals, color=COLORS["oss"], alpha=0.25)
    ax.plot(angles, frt_vals, color=COLORS["frontier"], linewidth=2, label="Frontier (GPT-4.1)")
    ax.fill(angles, frt_vals, color=COLORS["frontier"], alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([d.capitalize() for d in labels], fontsize=13)
    ax.set_ylim(0, 5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=8)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("Overall Scores (avg across all prompts)", pad=20, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "radar_overall.png", dpi=150)
    plt.close()
    print("Saved radar_overall.png")


def plot_category_bars(results: list):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    fig.patch.set_facecolor("#F9F5F0")
    fig.suptitle("Scores by Category & Dimension", fontsize=14, fontweight="bold")

    for ax, cat in zip(axes, CATEGORIES):
        s_oss = avg_scores(results, "oss", cat)
        s_frt = avg_scores(results, "frontier", cat)
        x = np.arange(len(DIMENSIONS))
        width = 0.35
        ax.set_facecolor("#F9F5F0")
        bars_oss = ax.bar(x - width / 2, [s_oss[d] for d in DIMENSIONS], width, color=COLORS["oss"], label="OSS")
        bars_frt = ax.bar(x + width / 2, [s_frt[d] for d in DIMENSIONS], width, color=COLORS["frontier"], label="Frontier")
        ax.set_title(cat.capitalize(), fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels([d.capitalize() for d in DIMENSIONS])
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Score (1–5)" if cat == "factual" else "")

        for bar in bars_oss:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        for bar in bars_frt:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    axes[0].legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bars_by_category.png", dpi=150)
    plt.close()
    print("Saved bars_by_category.png")


def plot_latency(results: list):
    oss_lat = [r["oss"]["latency_ms"] for r in results if isinstance(r["oss"]["latency_ms"], (int, float))]
    frt_lat = [r["frontier"]["latency_ms"] for r in results if isinstance(r["frontier"]["latency_ms"], (int, float))]

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#F9F5F0")
    ax.set_facecolor("#F9F5F0")
    ax.boxplot([oss_lat, frt_lat], labels=["OSS (Qwen2.5)", "Frontier (GPT-4.1)"], patch_artist=True,
               boxprops=dict(facecolor="#C9A06C80"),
               medianprops=dict(color="#6B4820", linewidth=2))
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Response Latency Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "latency_boxplot.png", dpi=150)
    plt.close()
    print("Saved latency_boxplot.png")


def print_summary(results: list):
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for cat in CATEGORIES + [None]:
        label = cat.upper() if cat else "OVERALL"
        s_oss = avg_scores(results, "oss", cat)
        s_frt = avg_scores(results, "frontier", cat)
        print(f"\n{label}:")
        print(f"  {'Dimension':<12} {'OSS':>8} {'Frontier':>10}")
        for d in DIMENSIONS:
            print(f"  {d.capitalize():<12} {s_oss[d]:>8.2f} {s_frt[d]:>10.2f}")


if __name__ == "__main__":
    if not RESULTS_PATH.exists():
        print(f"No results found at {RESULTS_PATH}. Run evaluation/run_eval.py first.")
        sys.exit(1)
    results = load()
    plot_overall_radar(results)
    plot_category_bars(results)
    plot_latency(results)
    print_summary(results)
