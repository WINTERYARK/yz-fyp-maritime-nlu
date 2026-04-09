"""
MLflow 实验追踪工具模块。
提供标准化的实验初始化、参数记录、指标记录功能。
"""
import json
from pathlib import Path

import mlflow


def setup_experiment(tracking_uri, experiment_name):
    """初始化 MLflow 实验环境。"""
    Path(tracking_uri).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"file://{tracking_uri}")
    mlflow.set_experiment(experiment_name)
    print(f"  [MLflow] 实验 '{experiment_name}' 就绪 | 存储: {tracking_uri}")


def start_run(run_name, params=None):
    """开始一个新的 MLflow 运行。"""
    run = mlflow.start_run(run_name=run_name)
    if params:
        # MLflow 要求参数值为字符串
        sanitized = {k: str(v) for k, v in params.items()}
        mlflow.log_params(sanitized)
    return run


def log_metrics(metrics, step=None):
    """记录一组指标。"""
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(key, value, step=step)


def log_artifact_file(file_path):
    """记录一个文件为 artifact。"""
    if Path(file_path).exists():
        mlflow.log_artifact(str(file_path))


def log_dict_as_artifact(data, filename):
    """将字典序列化为 JSON 并记录为 artifact。"""
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        mlflow.log_artifact(f.name, artifact_path=filename.rsplit('/', 1)[0] if '/' in filename else None)


def end_run():
    """结束当前 MLflow 运行。"""
    mlflow.end_run()


class MLflowCallback:
    """
    自定义 Trainer Callback，将训练指标实时写入 MLflow。
    兼容 HuggingFace Trainer 回调接口。
    """
    def __init__(self):
        from transformers import TrainerCallback
        self._base = TrainerCallback

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = state.global_step
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                try:
                    mlflow.log_metric(key, value, step=step)
                except Exception:
                    pass  # 静默处理 MLflow 日志错误，不影响训练

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return
        step = state.global_step
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                try:
                    mlflow.log_metric(key, value, step=step)
                except Exception:
                    pass


def create_mlflow_trainer_callback():
    """创建可被 Trainer 直接使用的 MLflow 回调。"""
    from transformers import TrainerCallback

    class _MLflowTrainerCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            step = state.global_step
            for key, value in logs.items():
                if isinstance(value, (int, float)):
                    try:
                        mlflow.log_metric(key, value, step=step)
                    except Exception:
                        pass

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics is None:
                return
            step = state.global_step
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    try:
                        mlflow.log_metric(key, value, step=step)
                    except Exception:
                        pass

    return _MLflowTrainerCallback()
