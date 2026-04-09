"""
Web Demo。
当前仅保留 v1 / v2。
"""
import json
import sys
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import DATA_PATHS, MODEL_VERSIONS, VISUALIZATION, get_device
from scripts.training.model import load_finetuned_model
from scripts.training.ner_utils import token_predictions_to_entities

DEVICE = get_device()
_model_cache = {}


def build_model_overrides(config):
    return {
        "intent_loss_weight": config.get("intent_loss_weight", 1.0),
        "ner_loss_weight": config.get("ner_loss_weight", 1.0),
        "intent_pooling": config.get("intent_pooling", "pooler"),
    }


def get_available_versions():
    return [version for version, config in MODEL_VERSIONS.items() if config["final_model_dir"].exists()]


def load_model(version):
    if version in _model_cache:
        return _model_cache[version]

    config = MODEL_VERSIONS[version]
    model_path = config["final_model_dir"]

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
    model.to(DEVICE)
    model.eval()
    _model_cache[version] = (model, tokenizer, id2intent, id2ner)
    return model, tokenizer, id2intent, id2ner


def get_model_info(version):
    config = MODEL_VERSIONS[version]
    meta_path = config["final_model_dir"] / "training_meta.json"
    info = f"**{config['display_name']}**\n"
    info += f"- 基座: `{config['pretrained_model_name']}`\n"
    info += f"- 策略: `{config['finetune_strategy']}`\n"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        info += f"- 训练时长: {meta.get('training_duration_seconds', 0) / 60:.1f} 分钟\n"

    metrics_path = VISUALIZATION["metrics_json"]
    if metrics_path.exists():
        all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if version in all_metrics:
            metrics = all_metrics[version]
            info += "\n**评估指标:**\n"
            info += f"- Intent Accuracy: `{metrics['intent']['accuracy']:.4f}`\n"
            info += f"- Intent F1: `{metrics['intent']['macro_f1']:.4f}`\n"
            info += f"- NER F1: `{metrics['ner']['entity_f1']:.4f}`\n"
    return info


def nlu_inference(text, version):
    if not text.strip():
        return "请提供指令", []

    available = get_available_versions()
    if not available:
        return "没有可用的模型", []
    if version not in available:
        version = available[-1]

    model, tokenizer, id2intent, id2ner = load_model(version)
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
    inputs = {k: v.to(DEVICE) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    intent_probs = torch.softmax(outputs["intent_logits"], dim=-1)[0]
    intent_id = int(torch.argmax(intent_probs).item())
    intent_result = {id2intent[i]: float(intent_probs[i]) for i in range(len(id2intent))}

    ner_preds = torch.argmax(outputs["ner_logits"][0], dim=-1).cpu().numpy()
    entities = token_predictions_to_entities(
        pred_ids=ner_preds,
        offset_starts=offset_starts,
        offset_ends=offset_ends,
        token_mask=valid_token_mask,
        id2ner=id2ner,
        text=text,
    )
    highlighted_res = {
        "text": text,
        "entities": [{"entity": entity["entity"], "start": entity["start"], "end": entity["end"]} for entity in entities],
    }
    intent_result[id2intent[intent_id]] = max(intent_result[id2intent[intent_id]], float(intent_probs[intent_id]) + 1e-6)
    return intent_result, highlighted_res


available_versions = get_available_versions()
default_version = available_versions[-1] if available_versions else "v2"
version_choices = {MODEL_VERSIONS[v]["display_name"]: v for v in available_versions}

with gr.Blocks(theme=gr.themes.Soft(), title="海事 NLU 调度系统") as demo:
    gr.Markdown("""
    # 🚢 智能海事 NLU 调度演示系统
    **毕业设计 (FYP) 成果展示** — 支持中英双语指令解析、意图识别与实体提取。
    """)

    with gr.Row():
        with gr.Column(scale=1):
            version_dropdown = gr.Dropdown(
                choices=list(version_choices.keys()),
                value=list(version_choices.keys())[-1] if version_choices else None,
                label="🔄 选择模型版本",
                interactive=True,
            )
            model_info = gr.Markdown(value=get_model_info(default_version) if available_versions else "暂无可用模型")

        with gr.Column(scale=2):
            input_text = gr.Textbox(label="海事通信指令输入", placeholder="例如：华达区交管，海巡01请求进入1号锚地。", lines=3)
            submit_btn = gr.Button("🔍 解析指令", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            output_intent = gr.Label(label="🎯 识别意图 (Intent)", num_top_classes=5)
        with gr.Column():
            output_ner = gr.HighlightedText(label="🏷️ 实体提取 (NER)", combine_adjacent=True, show_legend=True)

    def update_model_info(display_name):
        version = version_choices.get(display_name, default_version)
        return get_model_info(version)

    def run_inference(text, display_name):
        version = version_choices.get(display_name, default_version)
        return nlu_inference(text, version)

    version_dropdown.change(fn=update_model_info, inputs=version_dropdown, outputs=model_info)
    submit_btn.click(fn=run_inference, inputs=[input_text, version_dropdown], outputs=[output_intent, output_ner])

if __name__ == "__main__":
    demo.launch(share=False)
