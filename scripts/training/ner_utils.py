"""
NER 评估与展示辅助函数。
"""
from __future__ import annotations

from typing import Dict, Iterable, List


def token_predictions_to_char_labels(
    pred_ids: Iterable[int],
    offset_starts: Iterable[int],
    offset_ends: Iterable[int],
    token_mask: Iterable[int],
    id2ner: Dict[int, str],
    char_length: int,
) -> List[str]:
    """
    将 token 级预测投影回字符级 BIO 标签，保证不同 tokenizer 下评估口径一致。
    """
    char_labels = ["O"] * int(char_length)
    prev_entity_type = None
    prev_end = -1

    for pred_id, start, end, is_valid_token in zip(pred_ids, offset_starts, offset_ends, token_mask):
        if not int(is_valid_token):
            continue

        start = int(start)
        end = int(end)
        if start < 0 or end <= start or start >= char_length:
            prev_entity_type = None
            prev_end = -1
            continue

        label = id2ner.get(int(pred_id), "O")
        if label == "O":
            prev_entity_type = None
            prev_end = -1
            continue

        if "-" in label:
            _, entity_type = label.split("-", 1)
        else:
            entity_type = label

        span_end = min(end, char_length)
        is_contiguous = prev_entity_type == entity_type and start <= prev_end
        first_prefix = "I" if is_contiguous else "B"

        char_labels[start] = f"{first_prefix}-{entity_type}"
        for pos in range(start + 1, span_end):
            char_labels[pos] = f"I-{entity_type}"

        prev_entity_type = entity_type
        prev_end = span_end

    return char_labels


def char_labels_to_entities(char_labels: List[str], text: str) -> List[Dict[str, object]]:
    """
    将字符级 BIO 标签解码为实体 span。
    """
    entities: List[Dict[str, object]] = []
    current_type = None
    current_start = None

    for idx in range(len(char_labels) + 1):
        label = char_labels[idx] if idx < len(char_labels) else "O"

        if label == "O":
            if current_type is not None and current_start is not None:
                entities.append(
                    {
                        "entity": current_type,
                        "start": current_start,
                        "end": idx,
                        "text": text[current_start:idx],
                    }
                )
                current_type = None
                current_start = None
            continue

        if "-" in label:
            prefix, entity_type = label.split("-", 1)
        else:
            prefix, entity_type = "B", label

        starts_new = (
            current_type is None
            or prefix == "B"
            or entity_type != current_type
        )

        if starts_new:
            if current_type is not None and current_start is not None:
                entities.append(
                    {
                        "entity": current_type,
                        "start": current_start,
                        "end": idx,
                        "text": text[current_start:idx],
                    }
                )
            current_type = entity_type
            current_start = idx

    return entities


def token_predictions_to_entities(
    pred_ids: Iterable[int],
    offset_starts: Iterable[int],
    offset_ends: Iterable[int],
    token_mask: Iterable[int],
    id2ner: Dict[int, str],
    text: str,
) -> List[Dict[str, object]]:
    char_labels = token_predictions_to_char_labels(
        pred_ids=pred_ids,
        offset_starts=offset_starts,
        offset_ends=offset_ends,
        token_mask=token_mask,
        id2ner=id2ner,
        char_length=len(text),
    )
    return char_labels_to_entities(char_labels, text)
