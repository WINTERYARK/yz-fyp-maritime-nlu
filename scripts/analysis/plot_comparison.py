import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_VERSIONS = ("v1", "v2")


def plot_model_comparison():
    metrics_path = PROJECT_ROOT / "results/comparison_metrics.json"
    if not metrics_path.exists():
        print(f"❌ 找不到评估汇总文件: {metrics_path}")
        print("请先运行: python scripts/training/evaluate_all_models.py")
        return

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    versions = [version for version in SUPPORTED_VERSIONS if version in metrics]
    if not versions:
        print("❌ comparison_metrics.json 中没有 v1/v2 的评估结果。")
        print("请先运行: python scripts/training/evaluate_all_models.py")
        return

    labels = [metrics[v]["display_name"] for v in versions]
    intent_acc = [metrics[v]["intent"]["accuracy"] for v in versions]
    intent_f1 = [metrics[v]["intent"]["macro_f1"] for v in versions]
    ner_f1 = [metrics[v]["ner"]["entity_f1"] for v in versions]

    x = np.arange(len(versions))
    width = 0.25

    plt.figure(figsize=(12, 6), dpi=300)
    bars1 = plt.bar(x - width, intent_acc, width, label="Intent Accuracy", color="#4C72B0", edgecolor="black", alpha=0.85)
    bars2 = plt.bar(x, intent_f1, width, label="Intent Macro F1", color="#DD8452", edgecolor="black", alpha=0.85)
    bars3 = plt.bar(x + width, ner_f1, width, label="NER F1", color="#55A868", edgecolor="black", alpha=0.85)

    plt.title("V1-V2 Performance Comparison", fontsize=16, fontweight="bold")
    plt.ylabel("Score", fontsize=12)
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, 1.1)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="upper left", fontsize=10)

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            height = bar.get_height()
            plt.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    output_path = PROJECT_ROOT / "results/figures/comparison_v1_v2.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"✅ 成功！对比柱状图已保存为: {output_path}")


if __name__ == "__main__":
    plot_model_comparison()
