import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from synthetic_data_utils import load_bio_sentence_records, normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GENERIC_VESSELS = {
    "本船",
    "该船",
    "你船",
    "来船",
    "船舶",
    "vessel",
    "ship",
    "the vessel",
    "the ship",
}

PURE_AREA_TYPES = {
    "anchorage",
    "fairway",
    "traffic lane",
    "锚地",
    "航道",
    "警戒区",
    "浅区",
}

EXACT_LOCATIONS = {
    "1号锚地",
    "2号锚地",
    "tss dot three",
    "tss dot two",
    "main channel",
    "south channel",
    "north channel",
    "pilot station",
    "主航道",
    "南通道",
    "北进口",
    "亭江",
    "营前锚地",
}

ACTION_WORDS = {
    "turn",
    "anchor",
    "wait",
    "hold",
    "enter",
    "leave",
    "report",
    "maintain",
    "contact",
    "avoid",
    "转",
    "进入",
    "等待",
    "报告",
    "保持",
    "联系",
    "避开",
    "抛锚",
    "掉头",
}


def parse_args():
    parser = argparse.ArgumentParser(description="对 NER 数据做规则型自动初审，并导出候选修订项。")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/training/original_ner_working.csv",
        help="待审核的字符级 BIO 数据集。",
    )
    parser.add_argument(
        "--review-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_auto_audit_candidates_v1.csv",
        help="自动审核候选项 CSV 输出路径。",
    )
    parser.add_argument(
        "--review-jsonl",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_auto_audit_candidates_v1.jsonl",
        help="自动审核候选项 JSONL 输出路径。",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_auto_audit_summary_v1.json",
        help="自动审核汇总 JSON 输出路径。",
    )
    return parser.parse_args()


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def build_text_label_index(records):
    text_to_labels = defaultdict(set)
    text_to_count = Counter()
    for record in records:
        for entity in record["entities"]:
            text_key = normalize_text(entity["text"])
            if not text_key:
                continue
            text_to_labels[text_key].add(entity["type"])
            text_to_count[text_key] += 1
    return text_to_labels, text_to_count


def is_location_pattern(text_key: str):
    if text_key in EXACT_LOCATIONS:
        return True
    if re.search(r"\banchorage\s*\d+\b", text_key):
        return True
    if re.search(r"\d+号锚地", text_key):
        return True
    return False


def candidate_record(record, entity, issue_type, action, reason, source_rule, confidence, new_label="", new_span=""):
    return {
        "sentence_id": record["sentence_id"],
        "sentence": record["sentence"],
        "issue_type": issue_type,
        "old_span": entity["text"],
        "new_span": new_span,
        "old_label": entity["type"],
        "new_label": new_label,
        "action": action,
        "reason": reason,
        "source_rule": source_rule,
        "confidence": confidence,
    }


def audit_records(records):
    text_to_labels, text_to_count = build_text_label_index(records)
    candidates = []

    for record in records:
        for entity in record["entities"]:
            text = entity["text"]
            text_key = normalize_text(text)
            label = entity["type"]

            if label == "vessel" and text_key in GENERIC_VESSELS:
                candidates.append(
                    candidate_record(
                        record,
                        entity,
                        issue_type="false_positive",
                        action="delete",
                        reason="泛指词通常不应标注为 vessel。",
                        source_rule="generic_vessel_term",
                        confidence=0.95,
                    )
                )
                continue

            if text_key in PURE_AREA_TYPES and label != "area_type":
                candidates.append(
                    candidate_record(
                        record,
                        entity,
                        issue_type="wrong_type",
                        action="modify",
                        reason="该词更像区域类别词，通常应标注为 area_type。",
                        source_rule="pure_area_type",
                        confidence=0.9,
                        new_label="area_type",
                        new_span=text,
                    )
                )
                continue

            if is_location_pattern(text_key) and label != "location":
                candidates.append(
                    candidate_record(
                        record,
                        entity,
                        issue_type="wrong_type",
                        action="modify",
                        reason="该表达更像具体位置，通常应标注为 location。",
                        source_rule="concrete_location_pattern",
                        confidence=0.9,
                        new_label="location",
                        new_span=text,
                    )
                )
                continue

            if label == "action_modifier":
                lowered = text_key
                if lowered in ACTION_WORDS:
                    candidates.append(
                        candidate_record(
                            record,
                            entity,
                            issue_type="suspicious_modifier",
                            action="review",
                            reason="该词更像核心动作词，不一定适合标注为 action_modifier。",
                            source_rule="action_word_as_modifier",
                            confidence=0.75,
                        )
                    )
                    continue

            labels_for_text = text_to_labels.get(text_key, set())
            if len(labels_for_text) > 1:
                new_label = ""
                reason = f"同一实体文本在数据集中存在多种标签: {sorted(labels_for_text)}。"
                action = "review"
                source_rule = "cross_sample_label_inconsistency"
                confidence = 0.7

                if text_key in PURE_AREA_TYPES:
                    new_label = "area_type"
                    action = "modify"
                    reason += " 按当前规则更倾向于 area_type。"
                    confidence = 0.85
                elif is_location_pattern(text_key):
                    new_label = "location"
                    action = "modify"
                    reason += " 按当前规则更倾向于 location。"
                    confidence = 0.85

                candidates.append(
                    candidate_record(
                        record,
                        entity,
                        issue_type="label_inconsistency",
                        action=action,
                        reason=reason,
                        source_rule=source_rule,
                        confidence=confidence,
                        new_label=new_label,
                        new_span=text if new_label else "",
                    )
                )

    return candidates, text_to_count


def write_outputs(candidates, review_output: Path, review_jsonl: Path, summary_output: Path):
    ensure_parent(review_output)
    ensure_parent(review_jsonl)
    ensure_parent(summary_output)

    ordered = sorted(candidates, key=lambda item: (int(item["sentence_id"]), item["old_span"], item["issue_type"]))

    with review_output.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sentence_id",
            "sentence",
            "issue_type",
            "old_span",
            "new_span",
            "old_label",
            "new_label",
            "action",
            "reason",
            "source_rule",
            "confidence",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered)

    with review_jsonl.open("w", encoding="utf-8") as handle:
        for item in ordered:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "candidate_count": len(ordered),
        "issue_type_counts": dict(Counter(item["issue_type"] for item in ordered)),
        "action_counts": dict(Counter(item["action"] for item in ordered)),
        "source_rule_counts": dict(Counter(item["source_rule"] for item in ordered)),
    }
    with summary_output.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"已导出自动审核候选 CSV: {review_output}")
    print(f"已导出自动审核候选 JSONL: {review_jsonl}")
    print(f"已导出自动审核汇总: {summary_output}")
    print(f"候选修订项数量: {len(ordered)}")


def main():
    args = parse_args()
    records = load_bio_sentence_records(args.input)
    candidates, _ = audit_records(records)
    write_outputs(candidates, args.review_output, args.review_jsonl, args.summary_output)


if __name__ == "__main__":
    main()
