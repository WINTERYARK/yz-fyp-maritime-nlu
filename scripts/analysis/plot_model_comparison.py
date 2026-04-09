"""
全方位模型对比可视化 — 从 comparison_metrics.json 自动生成论文级图表。

生成图表:
    1. 分组柱状图 (Grouped Bar Chart) — Intent Acc / Intent F1 / NER F1
    2. 训练收敛折线图 (Training Convergence)
    3. 雷达图 (Radar Chart) — 多维能力对比
    4. 混淆矩阵热力图 (Confusion Matrix Heatmap)
    5. 参数效率对比图 (Parameter Efficiency)

用法:
    python scripts/analysis/plot_model_comparison.py
"""
import sys
import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import MODEL_VERSIONS, VISUALIZATION

# ============================================================
# 字体配置 — 支持中英文混排
# ============================================================
def setup_fonts():
    """配置 Matplotlib 字体。优先使用系统中文字体，回退到无衬线体。"""
    # macOS 常用中文字体
    zh_fonts = ['PingFang SC', 'Heiti SC', 'STHeiti', 'Songti SC', 'Arial Unicode MS']
    available_fonts = [f.name for f in fm.fontManager.ttflist]

    selected = None
    for font in zh_fonts:
        if font in available_fonts:
            selected = font
            break

    if selected:
        plt.rcParams['font.sans-serif'] = [selected, 'DejaVu Sans']
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 11

setup_fonts()

# 学术配色
DEFAULT_COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
COLORS = list(VISUALIZATION["color_list"])
if len(COLORS) < 3:
    for color in DEFAULT_COLORS:
        if color not in COLORS:
            COLORS.append(color)
        if len(COLORS) >= 3:
            break
DPI = VISUALIZATION["dpi"]


def load_metrics():
    """加载评估结果。"""
    metrics_path = VISUALIZATION["metrics_json"]
    if not metrics_path.exists():
        raise FileNotFoundError(f"评估结果不存在: {metrics_path}\n请先运行 evaluate_all_models.py")

    with open(metrics_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_output_dir():
    """确保输出目录存在。"""
    figures_dir = VISUALIZATION["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


# ============================================================
# 图表 1: 分组柱状图
# ============================================================
def plot_grouped_bar(metrics, figures_dir):
    """生成 Intent Accuracy / Intent F1 / NER F1 的分组柱状图。"""
    versions = list(metrics.keys())
    display_names = [metrics[v]["display_name"] for v in versions]

    intent_acc = [metrics[v]["intent"]["accuracy"] for v in versions]
    intent_f1 = [metrics[v]["intent"]["macro_f1"] for v in versions]
    ner_f1 = [metrics[v]["ner"]["entity_f1"] for v in versions]

    x = np.arange(len(versions))
    width = 0.25

    fig, ax = plt.subplots(figsize=VISUALIZATION["figsize_bar"], dpi=DPI)

    bars1 = ax.bar(x - width, intent_acc, width, label='Intent Accuracy',
                   color=COLORS[0], edgecolor='white', linewidth=0.5, alpha=0.9)
    bars2 = ax.bar(x, intent_f1, width, label='Intent Macro-F1',
                   color=COLORS[1], edgecolor='white', linewidth=0.5, alpha=0.9)
    bars3 = ax.bar(x + width, ner_f1, width, label='NER Entity F1',
                   color=COLORS[2], edgecolor='white', linewidth=0.5, alpha=0.9)

    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 数值标注
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 4), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.tight_layout()
    path = figures_dir / "grouped_bar_comparison.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 分组柱状图: {path}")


# ============================================================
# 图表 2: 训练收敛折线图
# ============================================================
def plot_training_convergence(metrics, figures_dir):
    """从各模型的 trainer_state.json 提取 loss 并绘制叠加曲线。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=DPI)

    line_styles = ['-', '--', '-.', ':']
    found_any = False

    for idx, (version, config) in enumerate(MODEL_VERSIONS.items()):
        if version not in metrics:
            continue

        # 查找 trainer_state.json
        output_dir = config.get("output_dir")
        if output_dir is None:
            continue

        state_path = Path(output_dir) / "trainer_state.json"
        if not state_path.exists():
            # 尝试从 checkpoint 中找
            checkpoints = sorted(Path(output_dir).glob("checkpoint-*"),
                               key=os.path.getmtime, reverse=True) if Path(output_dir).exists() else []
            if checkpoints:
                state_path = checkpoints[0] / "trainer_state.json"

        if not state_path.exists():
            continue

        with open(state_path, 'r', encoding='utf-8') as f:
            state = json.load(f)

        train_loss = []
        train_epochs = []
        eval_loss = []
        eval_epochs = []

        for entry in state.get('log_history', []):
            if 'loss' in entry:
                train_loss.append(entry['loss'])
                train_epochs.append(entry['epoch'])
            if 'eval_loss' in entry:
                eval_loss.append(entry['eval_loss'])
                eval_epochs.append(entry['epoch'])

        display_name = config.get("display_name", version)
        color = COLORS[idx % len(COLORS)]
        ls = line_styles[idx % len(line_styles)]

        if train_loss:
            ax1.plot(train_epochs, train_loss, label=display_name,
                    color=color, linewidth=2, linestyle=ls, alpha=0.85)
            found_any = True

        if eval_loss:
            ax2.plot(eval_epochs, eval_loss, label=display_name,
                    color=color, linewidth=2, linestyle=ls, marker='o',
                    markersize=3, alpha=0.85)

    if not found_any:
        print("  ⚠️  没有找到 trainer_state.json，跳过收敛图")
        plt.close()
        return

    for ax, title in [(ax1, 'Training Loss Convergence'), (ax2, 'Validation Loss Convergence')]:
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epochs', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=9, framealpha=0.9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    path = figures_dir / "training_convergence.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 训练收敛图: {path}")


# ============================================================
# 图表 3: 雷达图
# ============================================================
def plot_radar_chart(metrics, figures_dir):
    """多维能力雷达图。"""
    versions = list(metrics.keys())
    if len(versions) < 2:
        print("  ⚠️  少于 2 个模型，跳过雷达图")
        return

    # 维度
    categories = ['Intent Acc', 'Intent F1', 'NER F1', 'Param Efficiency', 'Inference Speed']
    N = len(categories)

    # 参数效率 = 1 - (trainable_ratio / 100), 归一化到 0-1
    # 推理速度 = 1 - normalized_latency
    max_latency = max(metrics[v]["efficiency"]["avg_inference_ms_per_sample"] for v in versions)
    max_latency = max(max_latency, 1)  # 防除零

    fig, ax = plt.subplots(figsize=VISUALIZATION["figsize_radar"], dpi=DPI,
                           subplot_kw=dict(projection='polar'))

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # 闭合

    for idx, version in enumerate(versions):
        m = metrics[version]
        values = [
            m["intent"]["accuracy"],
            m["intent"]["macro_f1"],
            m["ner"]["entity_f1"],
            1 - m["efficiency"]["trainable_ratio"] / 100,  # 越少可训练参数效率越高
            1 - m["efficiency"]["avg_inference_ms_per_sample"] / max_latency,  # 越快越好
        ]
        values += values[:1]

        color = COLORS[idx % len(COLORS)]
        ax.plot(angles, values, 'o-', linewidth=2, label=m["display_name"],
               color=color, markersize=6)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title('Multi-Dimensional Model Comparison', fontsize=15, fontweight='bold',
                pad=30, y=1.08)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

    plt.tight_layout()
    path = figures_dir / "radar_chart.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 雷达图: {path}")


# ============================================================
# 图表 4: 混淆矩阵热力图
# ============================================================
def plot_confusion_matrix(metrics, figures_dir):
    """为最优模型生成 Intent 混淆矩阵热力图。"""
    try:
        import seaborn as sns
    except ImportError:
        print("  ⚠️  需要 seaborn 库，跳过混淆矩阵")
        return

    # 选择最优模型 (Intent F1 最高)
    best_version = max(metrics.keys(), key=lambda v: metrics[v]["intent"]["macro_f1"])
    m = metrics[best_version]
    cm = np.array(m["intent"]["confusion_matrix"])
    intent_labels = m.get("intent_labels", [f"Intent_{i}" for i in range(cm.shape[0])])

    fig, ax = plt.subplots(figsize=VISUALIZATION["figsize_confusion"], dpi=DPI)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=intent_labels, yticklabels=intent_labels,
                ax=ax, linewidths=0.5, linecolor='white',
                cbar_kws={'shrink': 0.8})

    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(f'Intent Confusion Matrix — {m["display_name"]}',
                fontsize=14, fontweight='bold', pad=15)

    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = figures_dir / f"confusion_matrix_{best_version}.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 混淆矩阵: {path}")


# ============================================================
# 图表 5: 参数效率对比图
# ============================================================
def plot_parameter_efficiency(metrics, figures_dir):
    """可训练参数量 vs 性能的双轴对比图。"""
    versions = list(metrics.keys())
    display_names = [metrics[v]["display_name"] for v in versions]

    trainable_params = [metrics[v]["efficiency"]["trainable_params"] / 1e6 for v in versions]  # 百万
    intent_f1 = [metrics[v]["intent"]["macro_f1"] for v in versions]
    ner_f1 = [metrics[v]["ner"]["entity_f1"] for v in versions]

    x = np.arange(len(versions))
    width = 0.4

    fig, ax1 = plt.subplots(figsize=(12, 6), dpi=DPI)
    ax2 = ax1.twinx()

    # 柱状图 — 可训练参数量
    bars = ax1.bar(x, trainable_params, width, color=COLORS[0], alpha=0.6,
                   label='Trainable Params (M)', edgecolor='white')

    # 折线图 — F1 分数
    line1, = ax2.plot(x, intent_f1, 'o-', color=COLORS[1], linewidth=2.5,
                      markersize=8, label='Intent F1', zorder=5)
    line2, = ax2.plot(x, ner_f1, 's--', color=COLORS[2], linewidth=2.5,
                      markersize=8, label='NER F1', zorder=5)

    ax1.set_xlabel('Model Version', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Trainable Parameters (Million)', fontsize=12, color=COLORS[0])
    ax2.set_ylabel('F1 Score', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(display_names, fontsize=9)
    ax2.set_ylim(0, 1.1)

    # 柱状图数值标注
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}M',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', fontsize=9, fontweight='bold', color=COLORS[0])

    # 合并图例
    lines_labels = [bars, line1, line2]
    labs = ['Trainable Params (M)', 'Intent F1', 'NER F1']
    ax2.legend(lines_labels, labs, loc='upper left', fontsize=10, framealpha=0.9)

    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.grid(axis='y', linestyle='--', alpha=0.3)

    plt.title('Parameter Efficiency vs Performance', fontsize=15, fontweight='bold', pad=15)
    plt.tight_layout()
    path = figures_dir / "parameter_efficiency.png"
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  ✅ 参数效率图: {path}")


# ============================================================
# 主函数
# ============================================================
def main():
    print(f"\n{'#'*60}")
    print(f"  📊 生成模型对比可视化图表")
    print(f"{'#'*60}\n")

    metrics = load_metrics()
    figures_dir = ensure_output_dir()

    print(f"  📂 已加载 {len(metrics)} 个模型的评估结果")
    print(f"  📁 输出目录: {figures_dir}\n")

    plot_grouped_bar(metrics, figures_dir)
    plot_training_convergence(metrics, figures_dir)
    plot_radar_chart(metrics, figures_dir)
    plot_confusion_matrix(metrics, figures_dir)
    plot_parameter_efficiency(metrics, figures_dir)

    print(f"\n  ✅ 所有图表已生成至: {figures_dir}")
    print(f"  📊 共 5 张图表，分辨率 {DPI} DPI，适用于论文插图\n")


if __name__ == "__main__":
    main()
