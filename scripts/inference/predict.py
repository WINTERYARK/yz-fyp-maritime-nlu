"""
海事 NLU 推理脚本。
当前仅保留 v1 / v2。
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import DATA_PATHS, MODEL_VERSIONS, get_device
from scripts.training.model import load_finetuned_model
from scripts.training.ner_utils import token_predictions_to_entities


def build_model_overrides(config):
    return {
        "intent_loss_weight": config.get("intent_loss_weight", 1.0),
        "ner_loss_weight": config.get("ner_loss_weight", 1.0),
        "intent_pooling": config.get("intent_pooling", "pooler"),
    }


def load_model_and_mappings(version):
    config = MODEL_VERSIONS[version]
    model_path = config["final_model_dir"]
    if not model_path.exists():
        raise FileNotFoundError(f"模型不存在: {model_path}\n请先运行训练。")

    mappings_path = model_path / "label_mappings.json"
    if mappings_path.exists():
        mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
        id2intent = {int(i): label for i, label in enumerate(mappings["intent_labels"])}
        id2ner = {int(i): label for i, label in enumerate(mappings["ner_labels"])}
    else:
        import pandas as pd

        df = pd.read_csv(DATA_PATHS["training_csv"])
        intent_labels = sorted(list(set(df["intent"])))
        ner_labels = sorted(list(set(df["BIO_label"])))
        id2intent = {i: label for i, label in enumerate(intent_labels)}
        id2ner = {i: label for i, label in enumerate(ner_labels)}

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    model = load_finetuned_model(
        model_path,
        config["pretrained_model_name"],
        len(id2intent),
        len(id2ner),
        **build_model_overrides(config),
    )
    return model, tokenizer, id2intent, id2ner, config


def predict():
    parser = argparse.ArgumentParser(description="海事 NLU 推理预测")
    parser.add_argument("--version", type=str, default=None, choices=list(MODEL_VERSIONS.keys()), help="模型版本 (默认自动选择最新)")
    args = parser.parse_args()

    if args.version is None:
        for version in reversed(list(MODEL_VERSIONS.keys())):
            if MODEL_VERSIONS[version]["final_model_dir"].exists():
                args.version = version
                break
        if args.version is None:
            print("❌ 没有找到任何已训练的模型。请先运行训练。")
            return

    device = get_device()
    print(f"\n{'='*50}")
    print("  🚢 海事 NLU 多语言调度系统")
    print(f"{'='*50}")

    try:
        model, tokenizer, id2intent, id2ner, config = load_model_and_mappings(args.version)
        model.to(device)
        model.eval()
        print(f"  ✅ 已加载: {config['display_name']}")
        print(f"  💻 设备: {device}")
    except Exception as e:
        print(f"  ❌ 加载模型失败: {e}")
        return

    print("\n  💡 输入 'quit' 退出 | 输入 'switch' 切换模型")

    while True:
        text = input("\n  [请输入海事指令] >>> ")
        if text.lower() == "quit":
            print("  系统已安全关闭。")
            break
        if text.lower() == "switch":
            print("  可用模型版本:")
            for version, cfg in MODEL_VERSIONS.items():
                status = "✅" if cfg["final_model_dir"].exists() else "❌"
                print(f"    {status} {version}: {cfg['display_name']}")
            new_version = input("  请输入版本名称: ").strip()
            if new_version in MODEL_VERSIONS:
                try:
                    model, tokenizer, id2intent, id2ner, config = load_model_and_mappings(new_version)
                    model.to(device)
                    model.eval()
                    print(f"  ✅ 已切换到: {config['display_name']}")
                except Exception as e:
                    print(f"  ❌ 切换失败: {e}")
            continue
        if not text.strip():
            continue

        encoding = tokenizer(
            text,
            return_offsets_mapping=True,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        offset_mapping = encoding.pop("offset_mapping")[0]
        offset_starts = [int(pair[0]) for pair in offset_mapping]
        offset_ends = [int(pair[1]) for pair in offset_mapping]
        valid_token_mask = [int(start < end) for start, end in zip(offset_starts, offset_ends)]
        inputs = {k: v.to(device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        intent_id = torch.argmax(outputs["intent_logits"], dim=-1).item()
        top_prob = torch.softmax(outputs["intent_logits"], dim=-1)[0, intent_id].item()
        ner_preds = torch.argmax(outputs["ner_logits"][0], dim=-1).cpu().numpy()

        entities = token_predictions_to_entities(
            pred_ids=ner_preds,
            offset_starts=offset_starts,
            offset_ends=offset_ends,
            token_mask=valid_token_mask,
            id2ner=id2ner,
            text=text,
        )
        entities_text = [f"<{entity['entity']}>: {entity['text']}" for entity in entities]

        print(f"\n  {'─'*40}")
        print(f"  🎙️  原文:   {text}")
        print(f"  🎯  意图:   {id2intent[intent_id]}  (置信度: {top_prob:.2%})")
        print(f"  🏷️  实体:   {', '.join(entities_text) if entities_text else '未检测到实体'}")
        print(f"  {'─'*40}")


if __name__ == "__main__":
    predict()
