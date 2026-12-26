import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INPUT_CSV = Path("results/openvino_tinyllama_int4.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def load_rows():
    with INPUT_CSV.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def percentile_stats(values):
    arr = np.array(values, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
    }


def main():
    rows = load_rows()
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)

    print("=== Summary Latency Table (ms) ===")
    print(f"{'Mode':<12} {'Metric':<14} {'Mean':>8} {'p50':>8} {'p95':>8} {'p99':>8}")
    print("-" * 60)

    summary = {}
    for mode in ["sequential", "streaming"]:
        mode_rows = by_mode[mode]
        summary[mode] = {}
        for metric in ["stt_ms", "llm_ttft_ms", "llm_avg_itl_ms", "tts_ttfa_ms", "e2e_ttfa_ms"]:
            vals = [float(r[metric]) for r in mode_rows]
            st = percentile_stats(vals)
            summary[mode][metric] = st
            print(f"{mode:<12} {metric:<14} {st['mean']:>8} {st['p50']:>8} {st['p95']:>8} {st['p99']:>8}")

    # Figure 1: Stage-by-Stage Mean Latency Comparison (Sequential vs Streaming)
    modes = ["Sequential\n(Batch)", "Streaming\n(Sentence-Chunked)"]
    e2e_means = [summary["sequential"]["e2e_ttfa_ms"]["mean"], summary["streaming"]["e2e_ttfa_ms"]["mean"]]
    e2e_p95 = [summary["sequential"]["e2e_ttfa_ms"]["p95"], summary["streaming"]["e2e_ttfa_ms"]["p95"]]

    x = np.arange(len(modes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    b1 = ax.bar(x - width / 2, e2e_means, width, label="Mean E2E TTFA (ms)")
    b2 = ax.bar(x + width / 2, e2e_p95, width, label="p95 E2E TTFA (ms)")

    ax.axhline(800, color="red", linestyle="--", linewidth=1, label="Conversational Threshold (800 ms)")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("End-to-End Time-to-First-Audio (TinyLlama-1.1B INT4 CPU)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.legend()
    ax.bar_label(b1, padding=3, fontsize=8)
    ax.bar_label(b2, padding=3, fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_e2e_ttfa_comparison.png")
    plt.close(fig)

    # Figure 2: Tier-wise E2E TTFA (Simple vs Moderate vs Complex)
    tiers = ["simple", "moderate", "complex"]
    seq_tier = [
        np.mean([float(r["e2e_ttfa_ms"]) for r in by_mode["sequential"] if r["tier"] == t])
        for t in tiers
    ]
    str_tier = [
        np.mean([float(r["e2e_ttfa_ms"]) for r in by_mode["streaming"] if r["tier"] == t])
        for t in tiers
    ]

    x2 = np.arange(len(tiers))
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    ax.bar(x2 - width / 2, seq_tier, width, label="Sequential")
    ax.bar(x2 + width / 2, str_tier, width, label="Streaming")
    ax.set_ylabel("Mean E2E TTFA (ms)")
    ax.set_title("Latency Scaling Across Prompt Complexity Tiers")
    ax.set_xticks(x2)
    ax.set_xticklabels([t.capitalize() for t in tiers])
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_tier_scaling.png")
    plt.close(fig)

    print(f"\nSaved plots to {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()