import argparse
import csv
import json
import shutil
from pathlib import Path

from synthetic_data_utils import load_bio_sentence_records


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="准备 NER 人工审核材料：复制 working 集、导出句子级审核清单、生成修订日志模板。"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/training/original.csv",
        help="原始字符级 BIO 数据集。",
    )
    parser.add_argument(
        "--working-output",
        type=Path,
        default=PROJECT_ROOT / "data/training/original_ner_working.csv",
        help="复制出的 working 数据集。",
    )
    parser.add_argument(
        "--review-jsonl",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_sentence_review_v1.jsonl",
        help="句子级审核清单 JSONL 输出路径。",
    )
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_sentence_review_v1.csv",
        help="句子级审核清单 CSV 输出路径。",
    )
    parser.add_argument(
        "--fix-log-template",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_manual_fix_log_v1.csv",
        help="人工修订日志模板 CSV 输出路径。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已存在的输出文件。",
    )
    return parser.parse_args()


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def copy_working_dataset(src: Path, dst: Path, force: bool):
    if not src.exists():
        raise FileNotFoundError(f"输入数据集不存在: {src}")
    if dst.exists() and not force:
        print(f"working 数据集已存在，跳过复制: {dst}")
        return
    ensure_parent(dst)
    shutil.copy2(src, dst)
    print(f"已生成 working 数据集: {dst}")


def detect_sentence_issues(record):
    labels = record["labels"]
    issues = []

    for idx, label in enumerate(labels):
        if label == "O":
            continue
        if label.startswith("I-"):
            entity_type = label[2:]
            if idx == 0:
                issues.append("illegal_i_start")
                continue
            prev = labels[idx - 1]
            if prev not in {f"B-{entity_type}", f"I-{entity_type}"}:
                issues.append("illegal_i_transition")

    for entity in record["entities"]:
        text = entity["text"]
        if text != text.strip():
            issues.append("entity_edge_whitespace")
            break

    deduped = []
    seen = set()
    for issue in issues:
        if issue not in seen:
            deduped.append(issue)
            seen.add(issue)
    return deduped


def export_review_files(records, jsonl_path: Path, csv_path: Path, force: bool):
    if (jsonl_path.exists() or csv_path.exists()) and not force:
        print(f"审核清单已存在，跳过导出: {jsonl_path} / {csv_path}")
        return

    ensure_parent(jsonl_path)
    ensure_parent(csv_path)

    csv_rows = []
    with jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
        for record in records:
            issues = detect_sentence_issues(record)
            review_record = {
                "sentence_id": record["sentence_id"],
                "sentence": record["sentence"],
                "intent": record["intent"],
                "language": record["language"],
                "entity_count": len(record["entities"]),
                "entities": record["entities"],
                "issue_flags": issues,
                "needs_review": bool(issues),
            }
            jsonl_handle.write(json.dumps(review_record, ensure_ascii=False) + "\n")
            csv_rows.append(
                {
                    "sentence_id": record["sentence_id"],
                    "intent": record["intent"],
                    "language": record["language"],
                    "sentence": record["sentence"],
                    "entity_count": len(record["entities"]),
                    "issue_flags": "|".join(issues),
                    "entities_json": json.dumps(record["entities"], ensure_ascii=False),
                }
            )

    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        fieldnames = [
            "sentence_id",
            "intent",
            "language",
            "sentence",
            "entity_count",
            "issue_flags",
            "entities_json",
        ]
        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"已导出审核清单 JSONL: {jsonl_path}")
    print(f"已导出审核清单 CSV: {csv_path}")


def export_fix_log_template(path: Path, force: bool):
    if path.exists() and not force:
        print(f"修订日志模板已存在，跳过导出: {path}")
        return

    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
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
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

    print(f"已生成修订日志模板: {path}")


def main():
    args = parse_args()

    copy_working_dataset(args.input, args.working_output, force=args.force)
    records = load_bio_sentence_records(args.working_output)
    export_review_files(records, args.review_jsonl, args.review_csv, force=args.force)
    export_fix_log_template(args.fix_log_template, force=args.force)

    print("\n准备完成：")
    print(f"1. working 数据集: {args.working_output}")
    print(f"2. 审核清单 JSONL: {args.review_jsonl}")
    print(f"3. 审核清单 CSV: {args.review_csv}")
    print(f"4. 修订日志模板: {args.fix_log_template}")


if __name__ == "__main__":
    main()
