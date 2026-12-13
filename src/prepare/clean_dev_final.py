from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DROP_IDS = {"216319445", "242792012"}

EVIDENCE_PATCHES: dict[tuple[str, str, str], str] = {
    ("225368202", "value_monetization", "positive"): "the return of multiple features like loot boxes",
    ("225368202", "performance_bugs", "positive"): "constant bug fixes",
    ("230678617", "gameplay", "positive"): "collections of cars",
    ("229279539", "gameplay", "positive"): "creative expression through both its gameplay and the design of the world.",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_dev(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for rec in rows:
        rid = str(rec["review_id"])
        if rid in DROP_IDS:
            continue

        text = rec["review_text"]
        if rid == "231920389" and "Edit - Translation:" in text:
            text = text.split("Edit - Translation:", 1)[1].strip()

        new_ops = []
        for op in rec.get("opinions", []):
            key = (rid, op["aspect"], op["sentiment"])
            ev = EVIDENCE_PATCHES.get(key, op["evidence"]).strip()
            new_ops.append(
                {
                    "aspect": op["aspect"],
                    "sentiment": op["sentiment"],
                    "evidence": ev,
                }
            )

        new_ops.sort(key=lambda x: (x["aspect"], x["sentiment"]))
        cleaned.append(
            {
                "review_id": rid,
                "review_text": text,
                "opinions": new_ops,
            }
        )
    return cleaned


def sanity_check(dev_rows: list[dict[str, Any]], train_path: Path) -> None:
    dev_ids = [r["review_id"] for r in dev_rows]
    assert len(dev_ids) == len(set(dev_ids)), "Duplicate review_id in dev"

    missing_ev = 0
    for r in dev_rows:
        pairs = [(o["aspect"], o["sentiment"]) for o in r["opinions"]]
        assert len(pairs) == len(set(pairs)), f"Duplicate (aspect, sentiment) in {r['review_id']}"
        for o in r["opinions"]:
            if o["evidence"] not in r["review_text"]:
                missing_ev += 1

    print(f"Dev cleaned rows       : {len(dev_rows)}")
    print(f"Empty-opinion dev rows : {sum(1 for r in dev_rows if not r['opinions'])}")
    print(f"Evidence not substring : {missing_ev}")

    if train_path.exists():
        train_rows = load_jsonl(train_path)
        train_ids = {str(r["review_id"]) for r in train_rows}
        id_overlap = train_ids & set(dev_ids)
        train_texts = {r["review_text"].strip().lower() for r in train_rows}
        text_overlap = sum(1 for r in dev_rows if r["review_text"].strip().lower() in train_texts)
        print(f"Leakage review_id      : {len(id_overlap)}")
        print(f"Leakage exact text     : {text_overlap}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_dedup"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final"),
    )
    args = parser.parse_args()

    dev_in = args.input_dir / "dev_150.jsonl"
    train_in = args.input_dir / "train_850.jsonl"

    dev_cleaned = clean_dev(load_jsonl(dev_in))
    save_jsonl(args.output_dir / "dev_150.jsonl", dev_cleaned)

    if train_in.exists():
        train_rows = load_jsonl(train_in)
        for r in train_rows:
            r["opinions"] = sorted(r.get("opinions", []), key=lambda x: (x["aspect"], x["sentiment"]))
        save_jsonl(args.output_dir / "train_850.jsonl", train_rows)

    sanity_check(dev_cleaned, args.output_dir / "train_850.jsonl")
    print(f"Saved clean dataset to : {args.output_dir}")


if __name__ == "__main__":
    main()