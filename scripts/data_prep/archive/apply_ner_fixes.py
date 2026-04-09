import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from synthetic_data_utils import load_bio_sentence_records, sentence_to_bio_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="根据审核通过的 NER 候选项生成正式修订日志，并回写出清洗后的 BIO 数据集。"
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_auto_audit_candidates_v1.csv",
        help="带 decision 列的候选审核 CSV。",
    )
    parser.add_argument(
        "--working-input",
        type=Path,
        default=PROJECT_ROOT / "data/training/original_ner_working.csv",
        help="待回写的 working 数据集。",
    )
    parser.add_argument(
        "--fix-log-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_manual_fix_log_v1.csv",
        help="正式修订日志输出路径。",
    )
    parser.add_argument(
        "--cleaned-output",
        type=Path,
        default=PROJECT_ROOT / "data/training/original_ner_cleaned_v1.csv",
        help="清洗后的 BIO 数据集输出路径。",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_fix_apply_report_v1.json",
        help="执行报告输出路径。",
    )
    parser.add_argument(
        "--issue-output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/ner_fix_apply_issues_v1.jsonl",
        help="未成功应用的修订项输出路径。",
    )
    return parser.parse_args()


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def load_accepted_fixes(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    accepted = [row for row in rows if (row.get("decision") or "").strip().lower() == "accept"]
    return accepted


def export_fix_log(path: Path, rows):
    ensure_parent(path)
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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def find_entity_matches(record, old_span, old_label):
    matches = []
    for entity in record["entities"]:
        if entity["text"] == old_span and entity["type"] == old_label:
            matches.append(entity)
    return matches


def find_unique_span(sentence, target_text):
    positions = []
    start = 0
    while True:
        found = sentence.find(target_text, start)
        if found == -1:
            break
        positions.append((found, found + len(target_text)))
        start = found + 1
    if len(positions) == 1:
        return positions[0]
    return None


def apply_fix(record, fix):
    old_span = fix["old_span"]
    new_span = fix["new_span"]
    old_label = fix["old_label"]
    new_label = fix["new_label"]
    action = fix["action"]

    matches = find_entity_matches(record, old_span, old_label)
    if len(matches) == 0:
        return False, "no_matching_entity"
    if len(matches) > 1:
        return False, "ambiguous_matching_entity"

    target = matches[0]

    if action == "delete":
        record["entities"].remove(target)
        return True, "deleted"

    if action == "modify":
        final_span = new_span or old_span
        final_label = new_label or old_label

        if final_span == old_span:
            target["type"] = final_label
            return True, "relabeled"

        resolved = find_unique_span(record["sentence"], final_span)
        if resolved is None:
            return False, "new_span_not_unique_or_missing"

        target["text"] = final_span
        target["type"] = final_label
        target["start"] = resolved[0]
        target["end"] = resolved[1]
        return True, "span_and_label_modified"

    if action == "add":
        if not new_span or not new_label:
            return False, "missing_new_span_or_label"
        resolved = find_unique_span(record["sentence"], new_span)
        if resolved is None:
            return False, "new_span_not_unique_or_missing"
        record["entities"].append(
            {
                "text": new_span,
                "type": new_label,
                "start": resolved[0],
                "end": resolved[1],
            }
        )
        return True, "added"

    return False, "unsupported_action"


def records_to_rows(records):
    rows = []
    for record in sorted(records, key=lambda item: int(item["sentence_id"])):
        record["entities"] = sorted(record["entities"], key=lambda item: (item["start"], item["end"]))
        rows.extend(sentence_to_bio_rows(record, int(record["sentence_id"])))
    return rows


def write_rows(path: Path, rows):
    ensure_parent(path)
    fieldnames = ["sentence_id", "sentence", "intent", "char", "position_in_sentence", "BIO_label"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_issue_jsonl(path: Path, issues):
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as handle:
        for issue in issues:
            handle.write(json.dumps(issue, ensure_ascii=False) + "\n")


def write_report(path: Path, accepted_rows, applied_results):
    ensure_parent(path)
    summary = {
        "accepted_fix_count": len(accepted_rows),
        "applied_count": sum(1 for item in applied_results if item["applied"]),
        "skipped_count": sum(1 for item in applied_results if not item["applied"]),
        "status_counts": dict(Counter(item["status"] for item in applied_results)),
        "action_counts": dict(Counter(item["action"] for item in accepted_rows)),
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    accepted_rows = load_accepted_fixes(args.candidates)
    export_fix_log(args.fix_log_output, accepted_rows)

    records = load_bio_sentence_records(args.working_input)
    records_by_id = {str(record["sentence_id"]): record for record in records}

    applied_results = []
    issues = []

    for row in accepted_rows:
        sentence_id = str(row["sentence_id"])
        record = records_by_id.get(sentence_id)
        if record is None:
            result = {
                "sentence_id": sentence_id,
                "old_span": row["old_span"],
                "old_label": row["old_label"],
                "action": row["action"],
                "applied": False,
                "status": "missing_sentence_id",
            }
            applied_results.append(result)
            issues.append({**row, "status": "missing_sentence_id"})
            continue

        applied, status = apply_fix(record, row)
        result = {
            "sentence_id": sentence_id,
            "old_span": row["old_span"],
            "old_label": row["old_label"],
            "action": row["action"],
            "applied": applied,
            "status": status,
        }
        applied_results.append(result)
        if not applied:
            issues.append({**row, "status": status})

    rows = records_to_rows(list(records_by_id.values()))
    write_rows(args.cleaned_output, rows)
    write_report(args.report_output, accepted_rows, applied_results)
    write_issue_jsonl(args.issue_output, issues)

    print(f"已生成正式修订日志: {args.fix_log_output}")
    print(f"已导出清洗后数据集: {args.cleaned_output}")
    print(f"已导出执行报告: {args.report_output}")
    print(f"已导出未成功应用项: {args.issue_output}")
    print(
        f"accepted={len(accepted_rows)}, "
        f"applied={sum(1 for item in applied_results if item['applied'])}, "
        f"skipped={sum(1 for item in applied_results if not item['applied'])}"
    )


if __name__ == "__main__":
    main()
