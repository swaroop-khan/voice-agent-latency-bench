import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

INPUT_CSV = Path("results/judged_scores.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# IEEE single-column typography & sizing guidelines
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 8,
})


def load_rows():
    with INPUT_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in [
            "e2e_ttfa_ms",
            "llm_ttft_ms",
            "llm_avg_itl_ms",
            "coherence",
            "factual_accuracy",
            "completeness",
            "overall_score",
        ]:
            r[key] = float(r[key])
    return rows


def pct(vals, p):
    return round(float(np.percentile(vals, p)), 1)


def print_overall_table(by_sys):
    print("\n=== Table 1: Overall Local vs. Cloud Summary ===")
    print(f"{'System':<28} {'TTFA Mean':>9} {'p50':>7} {'p95':>7} {'Coh':>5} {'Acc':>5} {'Comp':>5} {'Score':>6}")
    print("-" * 80)
    for sys_name, rows in by_sys.items():
        ttfa = [r["e2e_ttfa_ms"] for r in rows]
        coh = np.mean([r["coherence"] for r in rows])
        acc = np.mean([r["factual_accuracy"] for r in rows])
        comp = np.mean([r["completeness"] for r in rows])
        ovr = np.mean([r["overall_score"] for r in rows])
        print(
            f"{sys_name:<28} {np.mean(ttfa):>9.1f} {pct(ttfa, 50):>7.1f} {pct(ttfa, 95):>7.1f} "
            f"{coh:>5.2f} {acc:>5.2f} {comp:>5.2f} {ovr:>6.2f}"
        )


def print_tier_table(by_sys):
    print("\n=== Table 2: Breakdown by Prompt Complexity Tier ===")
    print(f"{'System':<28} {'Tier':<9} {'TTFA Mean (ms)':>14} {'Score (/5)':>11}")
    print("-" * 66)
    for sys_name, rows in by_sys.items():
        for tier in ["simple", "moderate", "complex"]:
            t_rows = [r for r in rows if r["tier"] == tier]
            if not t_rows:
                continue
            mean_ttfa = np.mean([r["e2e_ttfa_ms"] for r in t_rows])
            mean_score = np.mean([r["overall_score"] for r in t_rows])
            print(f"{sys_name:<28} {tier.capitalize():<9} {mean_ttfa:>14.1f} {mean_score:>11.2f}")


def plot_latency_vs_accuracy(by_sys):
    # IEEE single-column width = 3.5 inches
    fig, ax = plt.subplots(figsize=(3.5, 2.9), dpi=600)

    styles = {
        "TinyLlama-1.1B-int4 (CPU)": {"color": "#D55E00", "marker": "o", "short": "TinyLlama-1.1B INT4 (CPU)"},
        "Groq gpt-oss-20b (Cloud)": {"color": "#0072B2", "marker": "^", "short": "Groq gpt-oss-20b (Cloud)"},
    }

    for sys_name, rows in by_sys.items():
        st = styles.get(sys_name, {"color": "#333333", "marker": "s", "short": sys_name})
        x = np.array([r["e2e_ttfa_ms"] for r in rows])
        y = np.array([r["overall_score"] for r in rows])

        # Individual prompt points
        ax.scatter(
            x, y,
            color=st["color"],
            marker=st["marker"],
            alpha=0.45,
            s=22,
            edgecolors="none",
            label=st["short"],
            zorder=2,
        )

        # Centroid (mean latency, mean quality score)
        mx, my = float(np.mean(x)), float(np.mean(y))
        ax.scatter(
            [mx], [my],
            color=st["color"],
            marker=st["marker"],
            s=75,
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
        )

        if "Cloud" in sys_name:
            # Place Groq callout below-left of its centroid so it stays inside the frame
            xytext, ha, va = (-18, -32), "right", "top"
        else:
            # Keep TinyLlama callout fully inside the plot area (away from the y-axis label)
            xytext, ha, va = (18, 28), "left", "bottom"

        ax.annotate(
            f"Mean\n({mx:.0f} ms, {my:.2f})",
            xy=(mx, my),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=6.5,
            color=st["color"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=st["color"], lw=0.6, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.7),
            zorder=5,
        )

    # 800 ms human conversational threshold; keep its label clear of the
    # high-scoring points clustered near the top of the plot.
    ax.axvline(800, color="#444444", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(
        1030, 4.82, "800 ms threshold",
        fontsize=6.2,
        color="#333333",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        zorder=3,
    )

    # Log scale so 680 ms Simple cloud and 24 s tail latency both read clearly
    ax.set_xscale("log")
    ax.set_xticks([500, 800, 1000, 2000, 5000, 10000, 25000])
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v >= 1000 else f"{int(v)}"))
    ax.set_xlim(420, 32000)

    ax.set_xlabel("End-to-End Time-to-First-Audio (ms, log scale)")
    ax.set_ylabel("Judge Quality Score (1–5)")
    ax.set_ylim(0.85, 5.30)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc")
    ax.set_title("Latency–Accuracy Trade-off (Streaming Mode)", pad=6)

    fig.tight_layout(pad=0.6)
    out_png = FIG_DIR / "fig3_latency_vs_accuracy.png"
    out_pdf = FIG_DIR / "fig3_latency_vs_accuracy.pdf"
    fig.savefig(out_png, dpi=600)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved IEEE scatter plot to:\n  - {out_png.resolve()}\n  - {out_pdf.resolve()}")


def main():
    rows = load_rows()
    by_sys = defaultdict(list)
    for r in rows:
        by_sys[r["system"]].append(r)

    print_overall_table(by_sys)
    print_tier_table(by_sys)
    plot_latency_vs_accuracy(by_sys)


if __name__ == "__main__":
    main()
