"""
统一实验配置中心 - 仅保留原始数据集实验的 v1 / v2。
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMMON_TRAINING = {
    "max_len": 128,
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 16,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "logging_steps": 5,
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "seed": 42,
    "fp16": False,
}

DATA_PATHS = {
    "original_training_csv": PROJECT_ROOT / "data/training/original.csv",
}

MODEL_VERSIONS = {
    "v1": {
        "display_name": "V1: RoBERTa-wwm",
        "pretrained_model_name": "hfl/chinese-roberta-wwm-ext",
        "base_model_type": "roberta",
        "finetune_strategy": "partial_unfreeze",
        "unfreeze_top_n_layers": 4,
        "num_train_epochs": 30,
        "learning_rate": 3e-5,
        "training_csv": DATA_PATHS["original_training_csv"],
        "output_dir": PROJECT_ROOT / "models/v1-results",
        "final_model_dir": PROJECT_ROOT / "models/v1",
    },
    "v2": {
        "display_name": "V2: XLM-RoBERTa Base",
        "pretrained_model_name": "FacebookAI/xlm-roberta-base",
        "base_model_type": "roberta",
        "finetune_strategy": "partial_unfreeze",
        "unfreeze_top_n_layers": 4,
        "num_train_epochs": 30,
        "learning_rate": 2e-5,
        "training_csv": DATA_PATHS["original_training_csv"],
        "output_dir": PROJECT_ROOT / "models/v2-results",
        "final_model_dir": PROJECT_ROOT / "models/v2",
    },
}

MLFLOW_CONFIG = {
    "tracking_uri": str(PROJECT_ROOT / "mlruns"),
    "experiment_name": "Maritime-NLU-Upgrade",
}

VISUALIZATION = {
    "figures_dir": PROJECT_ROOT / "results/figures",
    "metrics_json": PROJECT_ROOT / "results/comparison_metrics.json",
    "dpi": 300,
    "figsize_bar": (12, 7),
    "figsize_line": (12, 7),
    "figsize_radar": (10, 10),
    "figsize_confusion": (10, 8),
    "colors": {
        "v1": "#DD8452",
        "v2": "#4C72B0",
    },
    "color_list": ["#DD8452", "#4C72B0"],
}


def get_device():
    """自动检测最佳计算设备 (MPS > CUDA > CPU)。"""
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
