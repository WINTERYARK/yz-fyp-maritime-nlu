import csv
import json
import re
from collections import defaultdict
from pathlib import Path


ALLOWED_LANGUAGE_CODES = ("zh", "en", "mixed")
FALLBACK_LEXICONS = {
    "vessel": [
        "海巡01",
        "海巡071",
        "华航7号",
        "盛达轮",
        "Ains Ilgas",
        "Pacific Trader",
        "Eastern Pearl",
        "Blue Whale",
        "Hai Xun 01",
        "Orient Star",
    ],
    "location": [
        "1号锚地",
        "2号锚地",
        "主航道",
        "北进口",
        "南通道",
        "吴淞口",
        "Yangshan Port",
        "anchorage 1",
        "pilot station",
        "fairway",
    ],
    "area_type": [
        "锚地",
        "航道",
        "警戒区",
        "anchorage",
        "fairway",
        "traffic lane",
    ],
    "action_modifier": [
        "立即",
        "尽快",
        "slowly",
        "immediately",
        "carefully",
    ],
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def detect_language(sentence: str) -> str:
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", sentence or ""))
    has_latin = bool(re.search(r"[A-Za-z]", sentence or ""))
    if has_cjk and has_latin:
        return "mixed"
    if has_cjk:
        return "zh"
    return "en"


def parse_jsonl(path: Path):
    records = []
    if not path.exists():
        return records

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} 第 {line_no} 行不是合法 JSON: {exc}") from exc
    return records


def write_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_json_object(text: str) -> dict:
    stripped = (text or "").strip()
    if not stripped:
        raise ValueError("模型返回了空内容。")

    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("模型返回中没有可解析的 JSON 对象。")

    snippet = stripped[start:end + 1]
    return json.loads(snippet)


def extract_entities_from_char_labels(chars, labels):
    entities = []
    index = 0
    while index < len(chars):
        label = labels[index]
        if not label or label == "O":
            index += 1
            continue
        if not label.startswith("B-"):
            index += 1
            continue

        entity_type = label[2:]
        start = index
        end = index + 1
        while end < len(chars) and labels[end] == f"I-{entity_type}":
            end += 1

        entities.append(
            {
                "text": "".join(chars[start:end]),
                "type": entity_type,
                "start": start,
                "end": end,
            }
        )
        index = end
    return entities


def load_bio_sentence_records(path: Path):
    grouped = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            grouped[row["sentence_id"]].append(row)

    records = []
    for sentence_id in sorted(grouped, key=lambda value: int(value)):
        rows = sorted(grouped[sentence_id], key=lambda item: int(item["position_in_sentence"]))
        chars = [row["char"] for row in rows]
        labels = [row["BIO_label"] for row in rows]
        sentence = rows[0]["sentence"]
        records.append(
            {
                "sentence_id": int(sentence_id),
                "sentence": sentence,
                "intent": rows[0]["intent"],
                "language": detect_language(sentence),
                "chars": chars,
                "labels": labels,
                "entities": extract_entities_from_char_labels(chars, labels),
            }
        )
    return records


def build_seed_catalog(records):
    examples_by_intent = defaultdict(list)
    lexicon_by_type = defaultdict(list)
    seen_texts = defaultdict(set)

    for record in records:
        examples_by_intent[record["intent"]].append(
            {
                "sentence": record["sentence"],
                "language": record["language"],
                "entities": [
                    {"text": entity["text"], "type": entity["type"]}
                    for entity in record["entities"]
                ],
            }
        )
        for entity in record["entities"]:
            entity_type = entity["type"]
            entity_text = entity["text"]
            if entity_text and entity_text not in seen_texts[entity_type]:
                lexicon_by_type[entity_type].append(entity_text)
                seen_texts[entity_type].add(entity_text)

    for entity_type, fallback_values in FALLBACK_LEXICONS.items():
        for value in fallback_values:
            if value not in seen_texts[entity_type]:
                lexicon_by_type[entity_type].append(value)
                seen_texts[entity_type].add(value)

    return {
        "examples_by_intent": dict(examples_by_intent),
        "lexicon_by_type": dict(lexicon_by_type),
    }


def compute_entity_spans(sentence: str, entities):
    enriched = []
    used_ranges = []
    errors = []

    for raw_entity in entities:
        entity_text = str(raw_entity.get("text", "")).strip()
        entity_type = str(raw_entity.get("type", "")).strip()

        if not entity_text or not entity_type:
            errors.append(f"存在空实体字段: {raw_entity}")
            continue

        start = raw_entity.get("start")
        end = raw_entity.get("end")
        matched = None

        if isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(sentence) and sentence[start:end] == entity_text:
                matched = (start, end)

        if matched is None:
            search_from = 0
            while True:
                found_at = sentence.find(entity_text, search_from)
                if found_at == -1:
                    break
                candidate = (found_at, found_at + len(entity_text))
                overlaps = any(
                    max(candidate[0], used_start) < min(candidate[1], used_end)
                    for used_start, used_end in used_ranges
                )
                if not overlaps:
                    matched = candidate
                    break
                search_from = found_at + 1

        if matched is None:
            errors.append(f"实体 {entity_text!r} 无法在句子中精确定位。")
            continue

        used_ranges.append(matched)
        enriched.append(
            {
                "text": entity_text,
                "type": entity_type,
                "start": matched[0],
                "end": matched[1],
            }
        )

    enriched.sort(key=lambda item: item["start"])
    return enriched, errors


def validate_record(record, allowed_intents, allowed_entity_types, existing_sentences=None):
    errors = []
    sentence = str(record.get("sentence", "")).strip()
    intent = str(record.get("intent", "")).strip()
    language = str(record.get("language", "")).strip().lower() or detect_language(sentence)
    entities = record.get("entities", [])

    if not sentence:
        errors.append("sentence 为空。")
    if intent not in allowed_intents:
        errors.append(f"intent 不在允许列表中: {intent}")
    if language not in ALLOWED_LANGUAGE_CODES:
        language = detect_language(sentence)

    if not isinstance(entities, list):
        errors.append("entities 必须是列表。")
        entities = []

    for entity in entities:
        entity_type = str(entity.get("type", "")).strip()
        if entity_type not in allowed_entity_types:
            errors.append(f"实体类型不支持: {entity_type}")

    enriched_entities, span_errors = compute_entity_spans(sentence, entities)
    errors.extend(span_errors)

    normalized = normalize_text(sentence)
    if existing_sentences is not None and normalized in existing_sentences:
        errors.append("句子与现有数据重复。")

    clean_record = {
        "sentence": sentence,
        "intent": intent,
        "language": language,
        "entities": enriched_entities,
        "source": record.get("source", "synthetic"),
        "generator_model": record.get("generator_model"),
        "prompt_version": record.get("prompt_version", "v1"),
        "review_status": record.get("review_status", "pending"),
    }
    return clean_record, errors


def sentence_to_bio_rows(record, sentence_id: int):
    sentence = record["sentence"]
    labels = ["O"] * len(sentence)

    for entity in sorted(record.get("entities", []), key=lambda item: item["start"]):
        start = entity["start"]
        end = entity["end"]
        entity_type = entity["type"]

        if not (0 <= start < end <= len(sentence)):
            raise ValueError(f"句子 {sentence_id} 的实体 span 非法: {entity}")

        for position in range(start, end):
            prefix = "B" if position == start else "I"
            if labels[position] != "O":
                raise ValueError(f"句子 {sentence_id} 存在实体重叠: {entity}")
            labels[position] = f"{prefix}-{entity_type}"

    rows = []
    for position, char in enumerate(sentence):
        rows.append(
            {
                "sentence_id": sentence_id,
                "sentence": sentence,
                "intent": record["intent"],
                "char": char,
                "position_in_sentence": position,
                "BIO_label": labels[position],
            }
        )
    return rows
