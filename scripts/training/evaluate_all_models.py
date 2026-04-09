"""
模型评估汇总管线 — 统一评估当前保留版本（v1 / v2）并输出对比 JSON。

用法:
    python scripts/training/evaluate_all_models.py
"""
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import MODEL_VERSIONS, VISUALIZATION
from scripts.training.evaluate_model import evaluate_model

SUPPORTED_VERSIONS = ("v1", "v2")


def main():
    print(f"\n{'#'*60}")
    print(f"  🔬 模型评估汇总")
    print(f"  将评估当前保留版本: {', '.join(SUPPORTED_VERSIONS)}")
    print(f"{'#'*60}\n")

    all_results = {}
    versions_evaluated = []

    for version in SUPPORTED_VERSIONS:
        config = MODEL_VERSIONS[version]
        final_model_dir = config["final_model_dir"]
        if not final_model_dir.exists():
            print(f"  ⏭️  跳过 {config['display_name']} (模型未训练)")
            continue

        print(f"\n  {'─'*40}")
        print(f"  正在评估: {config['display_name']}")
        print(f"  {'─'*40}")

        try:
            results = evaluate_model(version, verbose=True)
            all_results[version] = results
            versions_evaluated.append(version)
        except Exception as e:
            print(f"  ❌ 评估失败: {e}")
            continue

    if not all_results:
        print("\n  ❌ 没有可评估的模型。请先运行训练。")
        return

    # 保存统一对比结果
    output_path = VISUALIZATION["metrics_json"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"  ✅ 全模型评估完成")
    print(f"  📊 已评估 {len(versions_evaluated)} 个模型版本")
    print(f"  📄 对比结果: {output_path}")
    print(f"{'='*60}")

    # 打印摘要表格
    print(f"\n  {'模型版本':<25} {'Intent Acc':>11} {'Intent F1':>10} {'NER F1':>8} {'可训练参数':>12}")
    print(f"  {'─'*70}")
    for ver in versions_evaluated:
        r = all_results[ver]
        intent_acc = r["intent"]["accuracy"]
        intent_f1 = r["intent"]["macro_f1"]
        ner_f1 = r["ner"]["entity_f1"]
        trainable = r["efficiency"]["trainable_params"]
        print(f"  {r['display_name']:<25} {intent_acc:>11.4f} {intent_f1:>10.4f} {ner_f1:>8.4f} {trainable:>12,}")

    print()


if __name__ == "__main__":
    main()
