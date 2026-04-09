import argparse
import json
from pathlib import Path

from synthetic_data_utils import (
    detect_language,
    load_bio_sentence_records,
    normalize_text,
    sentence_to_bio_rows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="合并并清洗多个字符级 BIO 训练集。")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[
            PROJECT_ROOT / "data/training/original.csv",
        ],
        help="待合并的数据集。后面的输入优先级更高。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/training/original.csv",
        help="清洗后的训练集输出路径。",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/merged_training_cleaning_report.json",
        help="清洗报告输出路径。",
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/merged_training_rejected_records.jsonl",
        help="被过滤句子的输出路径。",
    )
    parser.add_argument(
        "--drop-short-threshold",
        type=int,
        default=3,
        help="长度小于等于该值的句子会被视为过短。",
    )
    parser.add_argument(
        "--drop-extreme-length-threshold",
        type=int,
        default=300,
        help="长度大于该值的句子会被视为极长并过滤。",
    )
    return parser.parse_args()


def validate_roundtrip(record):
    try:
        sentence_to_bio_rows(record, 1)
    except Exception as exc:
        return False, str(exc)
    return True, None


def is_suspicious_unknown(record):
    if record["intent"] != "unknown":
        return False

    sentence = record["sentence"].strip()
    lowered = sentence.lower()

    if len(sentence) <= 5:
        return True

    action_keywords = [
        "请求",
        "请在",
        "请立即",
        "等待",
        "掉头",
        "报告",
        "进入",
        "避开",
        "保持",
        "联系",
        "重复",
        "please",
        "request",
        "report",
        "wait",
        "hold",
        "turn",
        "anchor",
        "contact",
        "avoid",
        "maintain",
        "channel",
        "destination",
        "pilot",
    ]
    return any(keyword in sentence or keyword in lowered for keyword in action_keywords)


def should_reject(record, args):
    sentence = record["sentence"].strip()

    if len(sentence) <= args.drop_short_threshold and record["intent"] in {"unknown", "wait_hold", "confirmation"}:
        return "too_short_for_training"

    if len(sentence) > args.drop_extreme_length_threshold:
        return "extreme_length"

    if is_suspicious_unknown(record):
        return "suspicious_unknown_intent"

    return None


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sentence_id", "sentence", "intent", "char", "position_in_sentence", "BIO_label"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    merged = {}
    rejected = []
    report = {
        "inputs": [str(path) for path in args.inputs],
        "source_sentence_counts": {},
        "replacements": [],
        "rejected_reason_counts": {},
    }

    for priority, input_path in enumerate(args.inputs):
        source_name = input_path.stem
        records = load_bio_sentence_records(input_path)
        report["source_sentence_counts"][source_name] = len(records)

        for record in records:
            record = {
                "sentence": record["sentence"],
                "intent": record["intent"],
                "language": detect_language(record["sentence"]),
                "entities": record["entities"],
                "source": source_name,
                "priority": priority,
            }

            is_valid, reason = validate_roundtrip(record)
            if not is_valid:
                rejected.append({"reason": f"invalid_structure:{reason}", "record": record})
                continue

            normalized = normalize_text(record["sentence"])
            existing = merged.get(normalized)
            if existing is None:
                merged[normalized] = record
                continue

            if record["priority"] >= existing["priority"]:
                report["replacements"].append(
                    {
                        "sentence": record["sentence"],
                        "old_intent": existing["intent"],
                        "new_intent": record["intent"],
                        "old_source": existing["source"],
                        "new_source": record["source"],
                    }
                )
                merged[normalized] = record

    kept_records = []
    for normalized, record in merged.items():
        reject_reason = should_reject(record, args)
        if reject_reason:
            rejected.append({"reason": reject_reason, "record": record})
            report["rejected_reason_counts"][reject_reason] = report["rejected_reason_counts"].get(reject_reason, 0) + 1
            continue
        kept_records.append(record)

    kept_records.sort(key=lambda item: (item["intent"], item["sentence"]))

    output_rows = []
    for sentence_id, record in enumerate(kept_records, start=1):
        clean_record = {
            "sentence": record["sentence"],
            "intent": record["intent"],
            "entities": record["entities"],
        }
        output_rows.extend(sentence_to_bio_rows(clean_record, sentence_id))

    write_csv(args.output, output_rows)
    write_jsonl(args.rejected_output, rejected)

    report["final_sentence_count"] = len(kept_records)
    report["final_row_count"] = len(output_rows)
    report["rejected_count"] = len(rejected)
    report["replacement_count"] = len(report["replacements"])

    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("--- 合并清洗完成 ---")
    print(f"输出文件: {args.output}")
    print(f"保留句子数: {len(kept_records)}")
    print(f"输出行数: {len(output_rows)}")
    print(f"替换冲突数: {len(report['replacements'])}")
    print(f"过滤句子数: {len(rejected)}")
    print(f"报告文件: {args.report_output}")


if __name__ == "__main__":
    main()
