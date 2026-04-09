import argparse
import json
from collections import Counter
from pathlib import Path

from synthetic_data_utils import (
    load_bio_sentence_records,
    normalize_text,
    parse_jsonl,
    validate_record,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="校验 Kimi 生成的海事 NLU 合成数据。")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/generated/synthetic_kimi_raw.jsonl",
        help="待校验的 JSONL 输入文件。",
    )
    parser.add_argument(
        "--existing-bio-path",
        type=Path,
        default=PROJECT_ROOT / "data/raw/multilingual_maritime_nlu.csv",
        help="现有 BIO 数据集，用于获取 intent/实体类型和去重。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/generated/synthetic_kimi_clean.jsonl",
        help="通过校验的 JSONL 输出文件。",
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/synthetic_kimi_validation_rejected.jsonl",
        help="拒绝样本输出文件。",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/synthetic_kimi_validation_report.json",
        help="校验统计报告输出文件。",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    base_records = load_bio_sentence_records(args.existing_bio_path)
    allowed_intents = sorted({record["intent"] for record in base_records})
    allowed_entity_types = sorted(
        {
            entity["type"]
            for record in base_records
            for entity in record["entities"]
        }
    )
    seen_sentences = {normalize_text(record["sentence"]) for record in base_records}

    raw_records = parse_jsonl(args.input)
    accepted = []
    rejected = []
    intent_counts = Counter()
    language_counts = Counter()
    entity_type_counts = Counter()

    for raw_record in raw_records:
        clean_record, errors = validate_record(
            record=raw_record,
            allowed_intents=allowed_intents,
            allowed_entity_types=allowed_entity_types,
            existing_sentences=seen_sentences,
        )
        if errors:
            rejected.append({"record": raw_record, "errors": errors})
            continue

        seen_sentences.add(normalize_text(clean_record["sentence"]))
        accepted.append(clean_record)
        intent_counts[clean_record["intent"]] += 1
        language_counts[clean_record["language"]] += 1
        for entity in clean_record["entities"]:
            entity_type_counts[entity["type"]] += 1

    write_jsonl(args.output, accepted)
    write_jsonl(args.rejected_output, rejected)

    report = {
        "input_records": len(raw_records),
        "accepted_records": len(accepted),
        "rejected_records": len(rejected),
        "intent_counts": dict(intent_counts),
        "language_counts": dict(language_counts),
        "entity_type_counts": dict(entity_type_counts),
        "allowed_intents": allowed_intents,
        "allowed_entity_types": allowed_entity_types,
    }
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("--- 校验完成 ---")
    print(f"输入记录: {len(raw_records)}")
    print(f"通过校验: {len(accepted)}")
    print(f"拒绝记录: {len(rejected)}")
    print(f"清洗输出: {args.output}")
    print(f"报告输出: {args.report_output}")


if __name__ == "__main__":
    main()
