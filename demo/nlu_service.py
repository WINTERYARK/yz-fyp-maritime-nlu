"""
NLU inference service wrapping the v2 MaritimeNLU model.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiment_config import MODEL_VERSIONS, get_device
from scripts.training.model import load_finetuned_model
from scripts.training.ner_utils import token_predictions_to_entities

DEVICE = get_device()

_model = None
_tokenizer = None
_id2intent = None
_id2ner = None


def _build_model_overrides(config: dict) -> dict:
    return {
        "intent_loss_weight": config.get("intent_loss_weight", 1.0),
        "ner_loss_weight": config.get("ner_loss_weight", 1.0),
        "intent_pooling": config.get("intent_pooling", "pooler"),
    }


def load_model():
    global _model, _tokenizer, _id2intent, _id2ner
    if _model is not None:
        return

    config = MODEL_VERSIONS["v2"]
    model_path = config["final_model_dir"]

    mappings = json.loads((model_path / "label_mappings.json").read_text(encoding="utf-8"))
    _id2intent = {i: label for i, label in enumerate(mappings["intent_labels"])}
    _id2ner = {i: label for i, label in enumerate(mappings["ner_labels"])}

    _tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True)
    _model = load_finetuned_model(
        model_path,
        config["pretrained_model_name"],
        len(_id2intent),
        len(_id2ner),
        **_build_model_overrides(config),
    )
    _model.to(DEVICE)
    _model.eval()
    print(f"[NLU] v2 model loaded on {DEVICE}")


def predict(text: str) -> dict:
    """Run NLU inference and return intent, entities, and confidence scores."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    text = text.strip()
    if not text:
        return {"intent": "unknown", "intent_confidence": 0.0, "entities": [], "all_intents": {}}

    encoding = _tokenizer(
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
    valid_token_mask = [int(s < e) for s, e in zip(offset_starts, offset_ends)]
    inputs = {k: v.to(DEVICE) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = _model(**inputs)

    intent_probs = torch.softmax(outputs["intent_logits"], dim=-1)[0]
    intent_id = int(torch.argmax(intent_probs).item())
    intent_label = _id2intent[intent_id]
    intent_confidence = float(intent_probs[intent_id])

    all_intents = {_id2intent[i]: round(float(intent_probs[i]), 4) for i in range(len(_id2intent))}

    ner_preds = torch.argmax(outputs["ner_logits"][0], dim=-1).cpu().numpy()
    entities = token_predictions_to_entities(
        pred_ids=ner_preds,
        offset_starts=offset_starts,
        offset_ends=offset_ends,
        token_mask=valid_token_mask,
        id2ner=_id2ner,
        text=text,
    )

    return {
        "intent": intent_label,
        "intent_confidence": round(intent_confidence, 4),
        "entities": entities,
        "all_intents": all_intents,
    }
