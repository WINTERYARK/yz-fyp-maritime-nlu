import argparse
import csv
from pathlib import Path

from synthetic_data_utils import parse_jsonl, sentence_to_bio_rows

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description="将 span 标注 JSONL 转为字符级 BIO CSV。")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data/generated/synthetic_kimi_clean.jsonl",
        help="已清洗的 span 标注 JSONL 文件。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/generated/synthetic_kimi_bio.csv",
        help="导出的字符级 BIO CSV 路径。",
    )
    parser.add_argument(
        "--merge-with",
        type=Path,
        default=None,
        help="可选。与现有 BIO CSV 合并。",
    )
    parser.add_argument(
        "--merged-output",
        type=Path,
        default=PROJECT_ROOT / "data/training/original_merged.csv",
        help="合并后 CSV 输出路径。",
    )
    parser.add_argument(
        "--start-sentence-id",
        type=int,
        default=1,
        help="导出 synthetic CSV 时的起始 sentence_id。",
    )
    return parser.parse_args()


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sentence_id", "sentence", "intent", "char", "position_in_sentence", "BIO_label"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    args = parse_args()
    records = parse_jsonl(args.input)

    rows = []
    sentence_id = args.start_sentence_id
    for record in records:
        rows.extend(sentence_to_bio_rows(record, sentence_id))
        sentence_id += 1

    write_csv(args.output, rows)
    print(f"已导出 synthetic BIO 数据: {args.output} ({len(records)} 句, {len(rows)} 行)")

    if args.merge_with:
        existing_rows = read_csv_rows(args.merge_with)
        if existing_rows:
            max_existing_id = max(int(row["sentence_id"]) for row in existing_rows)
        else:
            max_existing_id = 0

        merged_rows = existing_rows[:]
        next_sentence_id = max_existing_id + 1
        for record in records:
            merged_rows.extend(sentence_to_bio_rows(record, next_sentence_id))
            next_sentence_id += 1

        write_csv(args.merged_output, merged_rows)
        print(
            f"已导出合并数据: {args.merged_output} "
            f"(原始 {len(existing_rows)} 行, 合并后 {len(merged_rows)} 行)"
        )


if __name__ == "__main__":
    main()
