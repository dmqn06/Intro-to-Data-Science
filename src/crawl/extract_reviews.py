import argparse
import json
from pathlib import Path

from openpyxl import Workbook


def extract_reviews(input_path: Path, output_path: Path, limit: int) -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "reviews"
    worksheet.append(["review_id", "review_text"])

    with input_path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if worksheet.max_row - 1 >= limit:
                break
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Dòng {line_number} không phải JSON hợp lệ"
                ) from error

            raw_review = record.get("raw_review")
            if not isinstance(raw_review, dict):
                raise ValueError(
                    f"Dòng {line_number} không có trường raw_review hợp lệ"
                )

            worksheet.append(
                [
                    raw_review.get("recommendationid"),
                    raw_review.get("review", ""),
                ]
            )

    workbook.save(output_path)

    print(f"Đã tách {worksheet.max_row - 1} review vào: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tách review từ N record đầu của file JSONL ra XLSX."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit phải lớn hơn 0")

    extract_reviews(args.input, args.output, args.limit)


if __name__ == "__main__":
    main()