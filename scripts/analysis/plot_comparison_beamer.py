"""
Beamer-optimised V1-vs-V2 comparison charts (unified style).
Each chart ≈ 6.5 × 5 in @ 300 DPI — two can share one 16:9 slide.

Output:
  comparison_v1_v2.png         key metrics grouped bar
  comparison_ner_detail.png    NER P / R / F1
  grouped_bar_comparison.png   (same as comparison_v1_v2, kept for compat)
  radar_chart.png              multi-dim radar
  parameter_efficiency.png     params vs performance
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT = PROJECT_ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
METRICS = PROJECT_ROOT / "results" / "comparison_metrics.json"

C_V1   = "#DD8452"
C_V2   = "#4C72B0"
C_NER  = "#55A868"
C_UP   = "#2E7D32"
C_GRID = "#CCCCCC"
HALF   = (6.5, 5.0)
DPI    = 300

def _setup():
    zh = ["PingFang SC", "Heiti SC", "STHeiti", "Arial Unicode MS"]
    avail = {f.name for f in fm.fontManager.ttflist}
    pick = next((f for f in zh if f in avail), None)
    base = ["Helvetica Neue", "DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = ([pick] + base) if pick else base
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 13
_setup()

def load():
    with open(METRICS, encoding="utf-8") as f:
        return json.load(f)

def _bar_label(ax, bar, fmt=".3f"):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.013,
            f"{h:{fmt}}", ha="center", va="bottom",
            fontsize=13, fontweight="bold", color="#333")

def _delta(ax, x, y1, y2):
    if y2 <= y1:
        return
    pct = (y2 - y1) / y1 * 100
    ax.annotate(f"+{pct:.1f}%", xy=(x, (y1+y2)/2),
                fontsize=11, fontweight="bold", color=C_UP, ha="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#E8F5E9", ec=C_UP, lw=1.2))

def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", ls="--", alpha=0.4, color=C_GRID, zorder=0)
    ax.tick_params(labelsize=12)


# ================================================================
# 1. Key Metrics  (also saved as grouped_bar_comparison.png)
# ================================================================
def plot_key(m):
    items = [
        ("Intent\nAccuracy", "intent", "accuracy"),
        ("Intent\nMacro-F1", "intent", "macro_f1"),
        ("NER\nEntity F1",   "ner",    "entity_f1"),
    ]
    labels = [t[0] for t in items]
    v1 = [m["v1"][t[1]][t[2]] for t in items]
    v2 = [m["v2"][t[1]][t[2]] for t in items]
    x = np.arange(len(labels)); w = 0.30

    fig, ax = plt.subplots(figsize=HALF, dpi=DPI)
    b1 = ax.bar(x-w/2, v1, w, label="V1: RoBERTa-wwm", color=C_V1, edgecolor="white", lw=.8, zorder=3)
    b2 = ax.bar(x+w/2, v2, w, label="V2: XLM-R Base",  color=C_V2, edgecolor="white", lw=.8, zorder=3)
    for b in b1: _bar_label(ax, b)
    for b in b2: _bar_label(ax, b)
    for i in range(len(labels)):
        _delta(ax, x[i]+w/2+0.23, v1[i], v2[i])

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.08); ax.set_ylabel("Score", fontsize=14, fontweight="bold")
    ax.set_title("V1 vs V2 — Key Metrics", fontsize=17, fontweight="bold", pad=12)
    ax.legend(fontsize=12, loc="upper left", framealpha=.9, edgecolor=C_GRID, fancybox=True)
    _clean(ax)
    plt.tight_layout()
    for name in ["comparison_v1_v2.png", "grouped_bar_comparison.png"]:
        fig.savefig(OUT/name, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> comparison_v1_v2.png + grouped_bar_comparison.png")


# ================================================================
# 2. NER Detail
# ================================================================
def plot_ner(m):
    items = [("Precision","entity_precision"),("Recall","entity_recall"),("F1","entity_f1")]
    labels = [t[0] for t in items]
    v1 = [m["v1"]["ner"][t[1]] for t in items]
    v2 = [m["v2"]["ner"][t[1]] for t in items]
    x = np.arange(len(labels)); w = 0.30

    fig, ax = plt.subplots(figsize=HALF, dpi=DPI)
    b1 = ax.bar(x-w/2, v1, w, label="V1: RoBERTa-wwm", color=C_V1, edgecolor="white", lw=.8, zorder=3)
    b2 = ax.bar(x+w/2, v2, w, label="V2: XLM-R Base",  color=C_V2, edgecolor="white", lw=.8, zorder=3)
    for b in b1: _bar_label(ax, b)
    for b in b2: _bar_label(ax, b)
    for i in range(len(labels)):
        _delta(ax, x[i]+w/2+0.23, v1[i], v2[i])

    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=15, fontweight="bold")
    ax.set_ylim(0, 0.78); ax.set_ylabel("Score", fontsize=14, fontweight="bold")
    ax.set_title("NER Performance — V1 vs V2", fontsize=17, fontweight="bold", pad=12)
    ax.legend(fontsize=12, loc="upper left", framealpha=.9, edgecolor=C_GRID, fancybox=True)
    _clean(ax)
    plt.tight_layout()
    fig.savefig(OUT/"comparison_ner_detail.png", bbox_inches="tight")
    plt.close()
    print(f"  Saved -> comparison_ner_detail.png")


# ================================================================
# 3. Radar Chart
# ================================================================
def plot_radar(m):
    cats = ["Intent Acc", "Intent F1", "Intent Weighted F1", "NER F1", "NER Recall"]
    N = len(cats)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    def vals(v):
        d = m[v]
        return [
            d["intent"]["accuracy"],
            d["intent"]["macro_f1"],
            d["intent"]["weighted_f1"],
            d["ner"]["entity_f1"],
            d["ner"]["entity_recall"],
        ]

    v1v = vals("v1") + vals("v1")[:1]
    v2v = vals("v2") + vals("v2")[:1]

    fig, ax = plt.subplots(figsize=(5.8, 5.8), dpi=DPI, subplot_kw=dict(projection="polar"))

    ax.plot(angles, v1v, "o-", lw=2.2, label="V1: RoBERTa-wwm", color=C_V1, ms=7)
    ax.fill(angles, v1v, alpha=0.15, color=C_V1)
    ax.plot(angles, v2v, "s-", lw=2.2, label="V2: XLM-R Base",  color=C_V2, ms=7)
    ax.fill(angles, v2v, alpha=0.15, color=C_V2)

    # value annotations
    for a, v1, v2 in zip(angles[:-1], vals("v1"), vals("v2")):
        ax.text(a, v2+0.06, f"{v2:.3f}", ha="center", fontsize=10,
                fontweight="bold", color=C_V2)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], fontsize=10, color="#888")
    ax.set_title("Multi-Dimensional Comparison", fontsize=17, fontweight="bold", pad=30, y=1.08)
    ax.legend(fontsize=12, loc="lower right", bbox_to_anchor=(1.32, -0.05),
              framealpha=.9, edgecolor=C_GRID, fancybox=True)

    plt.tight_layout()
    fig.savefig(OUT/"radar_chart.png", bbox_inches="tight")
    plt.close()
    print(f"  Saved -> radar_chart.png")


# ================================================================
# 4. Parameter Efficiency
# ================================================================
def plot_params(m):
    versions = ["v1", "v2"]
    names = ["V1: RoBERTa-wwm", "V2: XLM-R Base"]
    params = [m[v]["efficiency"]["total_params"]/1e6 for v in versions]
    i_f1   = [m[v]["intent"]["macro_f1"] for v in versions]
    n_f1   = [m[v]["ner"]["entity_f1"] for v in versions]
    speed  = [m[v]["efficiency"]["avg_inference_ms_per_sample"] for v in versions]

    x = np.arange(len(versions)); w = 0.40

    fig, ax1 = plt.subplots(figsize=HALF, dpi=DPI)
    ax2 = ax1.twinx()

    bars = ax1.bar(x, params, w, color=C_V1, alpha=0.45, edgecolor=C_V1, lw=1.2,
                   label="Parameters (M)", zorder=2)
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x()+b.get_width()/2, h+3, f"{h:.0f} M",
                 ha="center", fontsize=13, fontweight="bold", color=C_V1)

    l1, = ax2.plot(x, i_f1, "o-", color=C_V2, lw=2.5, ms=9, label="Intent F1", zorder=5)
    l2, = ax2.plot(x, n_f1, "s--", color=C_NER, lw=2.5, ms=9, label="NER F1", zorder=5)

    for xi, y1, y2 in zip(x, i_f1, n_f1):
        ax2.text(xi+0.06, y1+0.02, f"{y1:.3f}", fontsize=11, fontweight="bold", color=C_V2)
        ax2.text(xi+0.06, y2-0.04, f"{y2:.3f}", fontsize=11, fontweight="bold", color=C_NER)

    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=13, fontweight="bold")
    ax1.set_ylabel("Parameters (Million)", fontsize=13, fontweight="bold", color=C_V1)
    ax2.set_ylabel("F1 Score", fontsize=13, fontweight="bold")
    ax2.set_ylim(0.3, 0.95)
    ax1.set_ylim(0, max(params)*1.25)

    handles = [bars, l1, l2]
    labs = ["Params (M)", "Intent F1", "NER F1"]
    ax2.legend(handles, labs, fontsize=11, loc="upper left", framealpha=.9,
               edgecolor=C_GRID, fancybox=True)

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.grid(axis="y", ls="--", alpha=0.3, color=C_GRID)
    ax1.tick_params(labelsize=12)
    ax2.tick_params(labelsize=12)

    ax1.set_title("Parameter Efficiency vs Performance", fontsize=16, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(OUT/"parameter_efficiency.png", bbox_inches="tight")
    plt.close()
    print(f"  Saved -> parameter_efficiency.png")


# ================================================================
def main():
    m = load()
    plot_key(m)
    plot_ner(m)
    plot_radar(m)
    plot_params(m)
    print("  All done.")

if __name__ == "__main__":
    main()
