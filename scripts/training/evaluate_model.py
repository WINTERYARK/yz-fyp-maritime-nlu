"""
统一评估模块。
当前仅保留原始数据集实验的 v1 / v2。
"""
import json
import sys
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report as intent_classification_report, confusion_matrix, f1_score, precision_score, recall_score
from seqeval.metrics import classification_report as ner_classification_report
from seqeval.metrics import f1_score as ner_f1_score, precision_score as ner_precision, recall_score as ner_recall
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import COMMON_TRAINING, MODEL_VERSIONS, get_device
from scripts.data_prep.data_processor import MaritimeDataset, load_and_process_data
from scripts.training.model import load_finetuned_model
from scripts.training.ner_utils import token_predictions_to_char_labels


def build_model_overrides(config):
    return {
        "intent_loss_weight": config.get("intent_loss_weight", 1.0),
        "ner_loss_weight": config.get("ner_loss_weight", 1.0),
        "intent_pooling": config.get("intent_pooling", "pooler"),
    }


def load_model_for_eval(version):
    config = MODEL_VERSIONS[version]
    model_dir = config["final_model_dir"]
    if not model_dir.exists():
        raise FileNotFoundError(f"模型不存在: {model_dir}，请先运行训练。")

    mappings_path = model_dir / "label_mappings.json"
    training_csv = config["training_csv"]
    if mappings_path.exists():
        mappings = json.loads(mappings_path.read_text(encoding="utf-8"))
        intent_labels = mappings["intent_labels"]
        ner_labels = mappings["ner_labels"]
    else:
        _, intent_set, ner_set = load_and_process_data(training_csv)
        intent_labels = sorted(list(intent_set))
        ner_labels = sorted(list(ner_set))

    id2intent = {i: label for i, label in enumerate(intent_labels)}
    id2ner = {i: label for i, label in enumerate(ner_labels)}

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = load_finetuned_model(
        model_dir,
        config["pretrained_model_name"],
        len(intent_labels),
        len(ner_labels),
        **build_model_overrides(config),
    )

    meta_path = model_dir / "training_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, tokenizer, intent_labels, ner_labels, id2intent, id2ner, meta, training_csv


def evaluate_model(version, verbose=True):
    device = get_device()
    config = MODEL_VERSIONS[version]

    if verbose:
        print(f"\n{'='*60}")
        print(f"  📊 评估模型: {config['display_name']}")
        print(f"  📂 模型路径: {config['final_model_dir']}")
        print(f"  💻 设备: {device}")
        print(f"{'='*60}\n")

    model, tokenizer, intent_labels, ner_labels, id2intent, id2ner, meta, training_csv = load_model_for_eval(version)
    model.to(device)
    model.eval()

    processed_data, _, _ = load_and_process_data(training_csv)
    intent2id = {label: i for i, label in enumerate(intent_labels)}
    ner2id = {label: i for i, label in enumerate(ner_labels)}
    full_dataset = MaritimeDataset(processed_data, tokenizer, intent2id, ner2id, max_len=COMMON_TRAINING["max_len"])

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(COMMON_TRAINING["seed"]),
    )
    val_loader = DataLoader(val_dataset, batch_size=COMMON_TRAINING["per_device_eval_batch_size"])

    all_intent_preds = []
    all_intent_labels = []
    all_ner_preds = []
    all_ner_labels_list = []
    total_inference_time = 0.0

    iterator = tqdm(val_loader, desc="Evaluating") if verbose else val_loader
    for batch in iterator:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        intent_label = batch["intent_label"].to(device)
        sample_indices = batch["sample_index"].cpu().tolist()
        offset_starts = batch["offset_starts"].cpu().numpy()
        offset_ends = batch["offset_ends"].cpu().numpy()
        valid_token_mask = batch["valid_token_mask"].cpu().numpy()

        start_time = time.time()
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=attention_mask)
        total_inference_time += time.time() - start_time

        intent_preds = torch.argmax(outputs["intent_logits"], dim=-1)
        all_intent_preds.extend(intent_preds.cpu().numpy())
        all_intent_labels.extend(intent_label.cpu().numpy())

        ner_preds = torch.argmax(outputs["ner_logits"], dim=-1).cpu().numpy()
        for i, sample_idx in enumerate(sample_indices):
            true_char_labels = processed_data[sample_idx]["ner_tags"]
            pred_char_labels = token_predictions_to_char_labels(
                pred_ids=ner_preds[i],
                offset_starts=offset_starts[i],
                offset_ends=offset_ends[i],
                token_mask=valid_token_mask[i],
                id2ner=id2ner,
                char_length=len(true_char_labels),
            )
            all_ner_labels_list.append(true_char_labels)
            all_ner_preds.append(pred_char_labels)

    avg_inference_ms = (total_inference_time / len(val_dataset)) * 1000 if len(val_dataset) > 0 else 0.0
    intent_acc = accuracy_score(all_intent_labels, all_intent_preds)
    intent_macro_f1 = f1_score(all_intent_labels, all_intent_preds, average="macro", zero_division=0)
    intent_weighted_f1 = f1_score(all_intent_labels, all_intent_preds, average="weighted", zero_division=0)
    intent_macro_precision = precision_score(all_intent_labels, all_intent_preds, average="macro", zero_division=0)
    intent_macro_recall = recall_score(all_intent_labels, all_intent_preds, average="macro", zero_division=0)
    intent_cm = confusion_matrix(all_intent_labels, all_intent_preds).tolist()

    ner_entity_f1 = ner_f1_score(all_ner_labels_list, all_ner_preds)
    ner_entity_precision = ner_precision(all_ner_labels_list, all_ner_preds)
    ner_entity_recall = ner_recall(all_ner_labels_list, all_ner_preds)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    results = {
        "model_version": version,
        "display_name": config["display_name"],
        "intent": {
            "accuracy": round(intent_acc, 4),
            "macro_f1": round(intent_macro_f1, 4),
            "weighted_f1": round(intent_weighted_f1, 4),
            "macro_precision": round(intent_macro_precision, 4),
            "macro_recall": round(intent_macro_recall, 4),
            "confusion_matrix": intent_cm,
        },
        "ner": {
            "entity_f1": round(ner_entity_f1, 4),
            "entity_precision": round(ner_entity_precision, 4),
            "entity_recall": round(ner_entity_recall, 4),
        },
        "efficiency": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_ratio": round(trainable_params / total_params * 100, 2) if total_params > 0 else 0,
            "avg_inference_ms_per_sample": round(avg_inference_ms, 2),
            "training_duration_seconds": meta.get("training_duration_seconds", 0),
        },
        "intent_labels": intent_labels,
    }

    if verbose:
        print(f"\n{'='*20} 评估报告 {'='*20}")
        print(f"\n[1] 意图识别 (Intent Classification):")
        print(f"    Accuracy:     {intent_acc:.4f}")
        print(f"    Macro F1:     {intent_macro_f1:.4f}")
        print(f"    Weighted F1:  {intent_weighted_f1:.4f}")
        print(f"    Precision:    {intent_macro_precision:.4f}")
        print(f"    Recall:       {intent_macro_recall:.4f}")
        print(f"\n[2] 命名实体识别 (NER):")
        print(f"    Entity F1:        {ner_entity_f1:.4f}")
        print(f"    Entity Precision: {ner_entity_precision:.4f}")
        print(f"    Entity Recall:    {ner_entity_recall:.4f}")
        print(f"\n[3] 效率指标:")
        print(f"    总参数量:    {total_params:,}")
        print(f"    可训练参数:  {trainable_params:,} ({results['efficiency']['trainable_ratio']}%)")
        print(f"    推理速度:    {avg_inference_ms:.2f} ms/sample")
        print(f"\n[4] Intent Classification Report:")
        print(intent_classification_report(all_intent_labels, all_intent_preds, target_names=intent_labels, zero_division=0))
        print(f"\n[5] NER Classification Report:")
        print(ner_classification_report(all_ner_labels_list, all_ner_preds, zero_division=0))
        print(f"{'='*50}")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="评估指定版本的海事 NLU 模型")
    parser.add_argument("--version", type=str, required=True, choices=list(MODEL_VERSIONS.keys()), help="要评估的模型版本")
    args = parser.parse_args()

    results = evaluate_model(args.version, verbose=True)
    output_path = PROJECT_ROOT / "results" / f"eval_{args.version}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  ✅ 评估结果已保存: {output_path}")


if __name__ == "__main__":
    main()
