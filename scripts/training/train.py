"""
海事 NLU 统一训练入口。
当前仅保留原始数据集实验的 v1 / v2。
"""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import COMMON_TRAINING, MLFLOW_CONFIG, MODEL_VERSIONS, get_device
from scripts.data_prep.data_processor import MaritimeDataset, load_and_process_data
from scripts.training.mlflow_utils import create_mlflow_trainer_callback, end_run, log_metrics, setup_experiment, start_run
from scripts.training.model import create_model_from_pretrained


def get_training_data_path(version):
    path = MODEL_VERSIONS[version]["training_csv"]
    if not path.exists():
        raise FileNotFoundError(f"训练数据集不存在: {path}")
    return path


class ProgressCallback(TrainerCallback):
    def __init__(self, model_version_name):
        self.model_version_name = model_version_name
        self.train_start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start_time = time.time()
        print(f"\n{'='*60}")
        print(f"  🚀 开始训练: {self.model_version_name}")
        print(f"  📊 总 Epochs: {args.num_train_epochs} | Batch Size: {args.per_device_train_batch_size}")
        print(f"  📈 学习率: {args.learning_rate} | 设备: {args.device}")
        print(f"{'='*60}\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        epoch = logs.get("epoch", 0)
        if "loss" in logs:
            lr = logs.get("learning_rate", 0)
            elapsed = time.time() - self.train_start_time if self.train_start_time else 0
            print(f"  [Train] Epoch {epoch:.1f} | Loss: {logs['loss']:.4f} | LR: {lr:.2e} | 已用时: {elapsed:.0f}s")
        if "eval_loss" in logs:
            print(f"  [Eval]  Epoch {epoch:.1f} | Val Loss: {logs['eval_loss']:.4f}")

    def on_train_end(self, args, state, control, **kwargs):
        elapsed = time.time() - self.train_start_time if self.train_start_time else 0
        print(f"\n{'='*60}")
        print(f"  🏁 训练完成: {self.model_version_name}")
        print(f"  ⏱️  总耗时: {elapsed / 60:.1f} 分钟")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="海事 NLU 多版本训练入口")
    parser.add_argument("--version", type=str, required=True, choices=list(MODEL_VERSIONS.keys()), help="要训练的模型版本")
    args = parser.parse_args()

    version = args.version
    config = MODEL_VERSIONS[version]
    device = get_device()

    print(f"\n{'#'*60}")
    print("  海事 NLU 训练系统")
    print(f"  模型版本: {config['display_name']}")
    print(f"  基座模型: {config['pretrained_model_name']}")
    print(f"  计算设备: {device}")
    print(f"{'#'*60}\n")

    data_path = get_training_data_path(version)
    processed_data, intent_labels_set, ner_labels_set = load_and_process_data(data_path)
    intent_labels = sorted(list(intent_labels_set))
    ner_labels = sorted(list(ner_labels_set))
    intent2id = {label: i for i, label in enumerate(intent_labels)}
    ner2id = {label: i for i, label in enumerate(ner_labels)}

    print(f"  📂 数据集: {len(processed_data)} 条句子")
    print(f"  🏷️  意图类别: {len(intent_labels)} | NER 标签: {len(ner_labels)}")

    tokenizer = AutoTokenizer.from_pretrained(config["pretrained_model_name"], use_fast=True)
    model, _ = create_model_from_pretrained(
        config["pretrained_model_name"],
        num_intent_labels=len(intent_labels),
        num_ner_labels=len(ner_labels),
        intent_loss_weight=config.get("intent_loss_weight", 1.0),
        ner_loss_weight=config.get("ner_loss_weight", 1.0),
        intent_pooling=config.get("intent_pooling", "pooler"),
    )

    if config["finetune_strategy"] == "partial_unfreeze":
        model.apply_partial_unfreeze(top_n_layers=config["unfreeze_top_n_layers"])
    model.to(device)

    full_dataset = MaritimeDataset(processed_data, tokenizer, intent2id, ner2id, max_len=COMMON_TRAINING["max_len"])
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(COMMON_TRAINING["seed"]),
    )
    print(f"  📊 训练集: {train_size} | 验证集: {val_size}")

    training_args_kwargs = dict(
        output_dir=str(config["output_dir"]),
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=COMMON_TRAINING["per_device_train_batch_size"],
        per_device_eval_batch_size=COMMON_TRAINING["per_device_eval_batch_size"],
        learning_rate=config["learning_rate"],
        warmup_steps=COMMON_TRAINING["warmup_steps"],
        weight_decay=COMMON_TRAINING["weight_decay"],
        logging_dir=str(PROJECT_ROOT / "logs" / version),
        logging_steps=COMMON_TRAINING["logging_steps"],
        eval_strategy=COMMON_TRAINING["eval_strategy"],
        save_strategy=COMMON_TRAINING["save_strategy"],
        load_best_model_at_end=COMMON_TRAINING["load_best_model_at_end"],
        metric_for_best_model=COMMON_TRAINING["metric_for_best_model"],
        greater_is_better=COMMON_TRAINING["greater_is_better"],
        save_total_limit=2,
        seed=COMMON_TRAINING["seed"],
    )
    if "use_mps_device" in inspect.signature(TrainingArguments.__init__).parameters:
        training_args_kwargs["use_mps_device"] = (device.type == "mps")
    training_args = TrainingArguments(**training_args_kwargs)

    setup_experiment(MLFLOW_CONFIG["tracking_uri"], MLFLOW_CONFIG["experiment_name"])
    start_run(
        run_name=version,
        params={
            "model_version": version,
            "pretrained_model": config["pretrained_model_name"],
            "finetune_strategy": config["finetune_strategy"],
            "num_train_epochs": config["num_train_epochs"],
            "learning_rate": config["learning_rate"],
            "batch_size": COMMON_TRAINING["per_device_train_batch_size"],
            "training_csv": str(data_path),
            "train_samples": train_size,
            "val_samples": val_size,
            "num_intent_labels": len(intent_labels),
            "num_ner_labels": len(ner_labels),
            "device": str(device),
        },
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        callbacks=[ProgressCallback(config["display_name"]), create_mlflow_trainer_callback()],
    )

    train_start = time.time()
    trainer.train()
    train_duration = time.time() - train_start

    final_model_dir = config["final_model_dir"]
    final_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    with open(final_model_dir / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "intent_labels": intent_labels,
                "ner_labels": ner_labels,
                "intent2id": intent2id,
                "ner2id": ner2id,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(final_model_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": version,
                "display_name": config["display_name"],
                "pretrained_model": config["pretrained_model_name"],
                "finetune_strategy": config["finetune_strategy"],
                "training_csv": str(data_path),
                "training_duration_seconds": train_duration,
                "train_size": train_size,
                "val_size": val_size,
                "intent_labels": intent_labels,
                "ner_labels": ner_labels,
                "device": str(device),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    log_metrics({"training_duration_seconds": train_duration})
    end_run()

    print(f"\n  ✅ 模型已保存至: {final_model_dir}")
    print(f"  ⏱️  训练总耗时: {train_duration / 60:.1f} 分钟")
    print("  📊 MLflow 运行已记录\n")


if __name__ == "__main__":
    main()
