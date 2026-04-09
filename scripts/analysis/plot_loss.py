import json
import matplotlib.pyplot as plt
import os
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import MODEL_VERSIONS


def plot_loss_curve(output_dir, save_path='training_loss_curve.png'):
    """
    解析 Transformers Trainer 生成的 trainer_state.json 并绘制 Loss 曲线。
    """
    # 1. 定位 trainer_state.json
    # 通常在输出目录的最外层，或者在最新的 checkpoint 文件夹内
    state_path = Path(output_dir) / "trainer_state.json"

    if not state_path.exists():
        # 如果外层没有，去最新的 checkpoint 文件夹找
        checkpoints = sorted(Path(output_dir).glob("checkpoint-*"), key=os.path.getmtime, reverse=True)
        if checkpoints:
            state_path = checkpoints[0] / "trainer_state.json"
        else:
            print(f"❌ 错误：在 {output_dir} 中找不到 trainer_state.json")
            return

    print(f"📊 正在从 {state_path} 加载训练日志...")

    with open(state_path, 'r', encoding='utf-8') as f:
        state = json.load(f)

    # 2. 提取数据
    train_loss = []
    train_epochs = []
    eval_loss = []
    eval_epochs = []

    for entry in state['log_history']:
        if 'loss' in entry:  # 训练 Loss 记录
            train_loss.append(entry['loss'])
            train_epochs.append(entry['epoch'])
        if 'eval_loss' in entry:  # 验证 Loss 记录
            eval_loss.append(entry['eval_loss'])
            eval_epochs.append(entry['epoch'])

    # 3. 开始绘图
    plt.figure(figsize=(10, 6), dpi=300)  # 高分辨率，适合打印

    # 绘制训练曲线
    plt.plot(train_epochs, train_loss, label='Training Loss',
             color='#1f77b4', linewidth=2, alpha=0.8)

    # 绘制验证曲线 (带点标记)
    if eval_loss:
        plt.plot(eval_epochs, eval_loss, label='Validation Loss',
                 color='#ff7f0e', linewidth=2, linestyle='--', marker='o', markersize=4)

    # 4. 美化图表 (符合学术论文风格)
    plt.title('Maritime NLU Model: Training vs Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', fontsize=10)

    # 限制 y 轴起始点，让曲线更好看
    if train_loss:
        plt.ylim(0, max(train_loss) * 1.1)

    # 5. 保存与展示
    plt.tight_layout()
    save_path = Path(save_path)
    if not save_path.is_absolute():
        save_path = PROJECT_ROOT / save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    print(f"✅ 成功！曲线图已保存至: {save_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="绘制指定版本的训练/验证损失曲线")
    parser.add_argument("--version", type=str, default="v2", choices=list(MODEL_VERSIONS.keys()))
    parser.add_argument("--save-path", type=str, default="")
    args = parser.parse_args()

    results_dir = MODEL_VERSIONS[args.version]["output_dir"]
    if not os.path.exists(results_dir):
        print(f"❌ 文件夹 {results_dir} 不存在，请先训练 {args.version}")
    else:
        save_path = args.save_path or (PROJECT_ROOT / "results/figures" / f"{args.version}_loss_curve.png")
        plot_loss_curve(results_dir, save_path=save_path)
