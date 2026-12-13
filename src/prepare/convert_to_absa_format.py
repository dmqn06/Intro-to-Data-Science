from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def convert_record(
    record: dict[str, Any],
    use_raw_text: bool = False,
    keep_aspects: set[str] | None = None,
    drop_aspects: set[str] | None = None,
) -> dict[str, Any]:
    text = record.get("review_text") if use_raw_text else (record.get("text_clean") or record.get("review_text") or "")
    opinions = []
    for op in record.get("opinions", []):
        aspect = op["aspect"]
        if keep_aspects and aspect not in keep_aspects:
            continue
        if drop_aspects and aspect in drop_aspects:
            continue
        opinions.append(
            {
                "aspect": aspect,
                "sentiment": op["sentiment"],
                "evidence": op.get("evidence_text", op.get("evidence", "")),
            }
        )
    return {
        "review_id": str(record["review_id"]),
        "review_text": text,
        "opinions": opinions,
    }


def convert_file(
    input_path: Path,
    output_path: Path,
    use_raw_text: bool = False,
    exclude_statuses: set[str] | None = None,
    keep_aspects: set[str] | None = None,
    drop_aspects: set[str] | None = None,
    drop_empty_opinions: bool = False,
    as_json_array: bool = False,
) -> dict[str, int]:
    converted: list[dict[str, Any]] = []
    stats = {
        "input_records": 0,
        "dropped_by_status": 0,
        "dropped_empty_opinions": 0,
        "output_records": 0,
        "output_opinions": 0,
    }
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            stats["input_records"] += 1
            record = json.loads(line)
            if exclude_statuses and record.get("status") in exclude_statuses:
                stats["dropped_by_status"] += 1
                continue
            item = convert_record(
                record,
                use_raw_text=use_raw_text,
                keep_aspects=keep_aspects,
                drop_aspects=drop_aspects,
            )
            if drop_empty_opinions and not item["opinions"]:
                stats["dropped_empty_opinions"] += 1
                continue
            converted.append(item)
            stats["output_opinions"] += len(item["opinions"])

    stats["output_records"] = len(converted)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if as_json_array:
        output_path.write_text(
            json.dumps(converted, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        with output_path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in converted:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert train_850.jsonl and dev_150.jsonl to compact ABSA format (review_id, review_text, opinions)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1"),
        help="Directory containing train_850.jsonl and dev_150.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted"),
        help="Directory to save converted train and dev files.",
    )
    parser.add_argument(
        "--use-raw-text",
        action="store_true",
        help="Use raw review_text instead of text_clean (default uses text_clean so evidence aligns cleanly).",
    )
    parser.add_argument(
        "--exclude-statuses",
        nargs="*",
        default=[],
        help="Optional status codes to filter out (e.g. --exclude-statuses wl na).",
    )
    parser.add_argument(
        "--keep-aspects",
        nargs="*",
        default=[],
        help="Keep only opinions matching these aspects (e.g. --keep-aspects gameplay performance_bugs story graphics value_monetization audio).",
    )
    parser.add_argument(
        "--drop-aspects",
        nargs="*",
        default=[],
        help="Drop opinions matching these aspects (e.g. --drop-aspects online_multiplayer ui_ux external_services).",
    )
    parser.add_argument(
        "--drop-empty-opinions",
        action="store_true",
        help="Drop reviews that have 0 opinions after aspect filtering (default keeps them as negative examples).",
    )
    parser.add_argument(
        "--json-array",
        action="store_true",
        help="Write pretty-printed .json array files instead of .jsonl.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exclude_set = set(args.exclude_statuses)
    keep_set = set(args.keep_aspects) or None
    drop_set = set(args.drop_aspects) or None
    ext = ".json" if args.json_array else ".jsonl"

    pairs = [
        ("train_850.jsonl", f"train_850{ext}"),
        ("dev_150.jsonl", f"dev_150{ext}"),
    ]
    for src_name, dst_name in pairs:
        src = args.input_dir / src_name
        dst = args.output_dir / dst_name
        stats = convert_file(
            input_path=src,
            output_path=dst,
            use_raw_text=args.use_raw_text,
            exclude_statuses=exclude_set,
            keep_aspects=keep_set,
            drop_aspects=drop_set,
            drop_empty_opinions=args.drop_empty_opinions,
            as_json_array=args.json_array,
        )
        print(
            f"Converted {src} -> {dst} "
            f"(records={stats['output_records']}/{stats['input_records']}, "
            f"opinions={stats['output_opinions']}, "
            f"dropped_status={stats['dropped_by_status']}, "
            f"dropped_empty={stats['dropped_empty_opinions']})"
        )


if __name__ == "__main__":
    main()
