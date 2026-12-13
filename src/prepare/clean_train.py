from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def find_raw_bilingual_ids(raw_path: Path) -> set[str]:
    if not raw_path.exists():
        return set()
    ids: set[str] = set()
    for rec in load_jsonl(raw_path):
        notes = (rec.get("notes") or "").lower()
        if "bilingual" in notes or "translation" in notes:
            ids.add(str(rec["review_id"]))
    return ids


def clean_train(final_dir: Path, raw_train_path: Path) -> None:
    train_path = final_dir / "train_850.jsonl"
    dev_path = final_dir / "dev_150.jsonl"

    rows = load_jsonl(train_path)
    raw_bilingual = find_raw_bilingual_ids(raw_train_path)
    handled_bilingual = {"225000421", "243079565"}

    seen_texts: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    dup_dropped: list[str] = []

    for rec in rows:
        rid = str(rec["review_id"])
        text = rec["review_text"]

        if rid == "225000421" and "\n---\n" in text:
            text = text.split("\n---\n", 1)[0].strip()
        elif rid == "243079565" and "\n\nBG3 cierpi" in text:
            text = text.split("\n\nBG3 cierpi", 1)[0].strip()

        norm = text.strip().lower()
        if norm in seen_texts:
            dup_dropped.append(rid)
            continue
        seen_texts.add(norm)

        ops = sorted(rec.get("opinions", []), key=lambda x: (x["aspect"], x["sentiment"]))
        for op in ops:
            assert op["evidence"] in text, f"Evidence mismatch in {rid}"

        cleaned.append({"review_id": rid, "review_text": text, "opinions": ops})

    dev_rows = load_jsonl(dev_path)
    dev_ids = {str(r["review_id"]) for r in dev_rows}
    dev_texts = {r["review_text"].strip().lower() for r in dev_rows}
    assert not ({r["review_id"] for r in cleaned} & dev_ids), "review_id leakage with dev"
    assert not (seen_texts & dev_texts), "exact text leakage with dev"

    save_jsonl(train_path, cleaned)

    unhandled = sorted((raw_bilingual & {r["review_id"] for r in cleaned}) - handled_bilingual)
    print(f"Train cleaned rows        : {len(cleaned)} (dropped {len(dup_dropped)} exact dups: {dup_dropped})")
    print(f"Empty-opinion train rows  : {sum(1 for r in cleaned if not r['opinions'])}")
    print(f"Other bilingual in notes  : {unhandled}")


if __name__ == "__main__":
    clean_train(
        Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final"),
        Path("data/labeled/steam_absa_1k_v1/train_850.jsonl"),
    )