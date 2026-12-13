from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_DROP_ASPECTS = {"external_services", "ui_ux", "online_multiplayer"}
ALLOWED_ASPECTS = {
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
}
ALLOWED_SENTIMENTS = {"positive", "negative", "neutral"}


def load_raw_metadata(raw_path: Path) -> tuple[set[str], set[str]]:
    wl_ids: set[str] = set()
    bilingual_ids: set[str] = set()
    if not raw_path.exists():
        return wl_ids, bilingual_ids

    with raw_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = str(rec["review_id"])
            if rec.get("status") == "wl":
                wl_ids.add(rid)
            notes = (rec.get("notes") or "").lower()
            if "bilingual" in notes or "translation" in notes:
                bilingual_ids.add(rid)
    return wl_ids, bilingual_ids


def detect_noise_flags(review_id: str, text: str, bilingual_ids: set[str]) -> list[str]:
    flags: list[str] = []
    if review_id in bilingual_ids or "translation:" in text.lower():
        flags.append("bilingual")

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 20:
        short_lines = sum(1 for ln in lines if len(ln.split()) <= 2)
        if short_lines / len(lines) >= 0.6:
            flags.append(f"spam_list({len(lines)}_lines)")

    non_ascii_alpha = sum(1 for ch in text if ch.isalpha() and ord(ch) > 127)
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha >= 30 and (non_ascii_alpha / total_alpha) >= 0.05 and "bilingual" not in flags:
        flags.append("non_ascii_text")

    return flags


def filter_formatted_file(
    input_path: Path,
    output_path: Path,
    drop_aspects: set[str],
    wl_ids: set[str],
    bilingual_ids: set[str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    removed_by_aspect: Counter[str] = Counter()
    kept_by_aspect: Counter[str] = Counter()
    kept_by_sentiment: Counter[str] = Counter()
    flagged: list[tuple[str, list[str]]] = []

    opinions_before = 0
    opinions_after = 0
    dedup_removed = 0
    wl_dropped = 0
    became_empty = 0
    total_empty_after = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            rid = str(record["review_id"])
            if rid in wl_ids:
                wl_dropped += 1
                continue

            old_ops = record.get("opinions", [])
            opinions_before += len(old_ops)

            seen_pairs: set[tuple[str, str]] = set()
            new_ops: list[dict[str, Any]] = []
            for op in old_ops:
                asp = op.get("aspect", "").strip()
                sent = op.get("sentiment", "").strip()
                if asp in drop_aspects:
                    removed_by_aspect[asp] += 1
                    continue

                assert asp in ALLOWED_ASPECTS, f"Unexpected aspect {asp!r} in {rid}"
                assert sent in ALLOWED_SENTIMENTS, f"Unexpected sentiment {sent!r} in {rid}"

                pair = (asp, sent)
                if pair in seen_pairs:
                    dedup_removed += 1
                    continue

                seen_pairs.add(pair)
                new_ops.append(
                    {
                        "aspect": asp,
                        "sentiment": sent,
                        "evidence": op.get("evidence", "").strip(),
                    }
                )
                kept_by_aspect[asp] += 1
                kept_by_sentiment[sent] += 1

            if old_ops and not new_ops:
                became_empty += 1
            if not new_ops:
                total_empty_after += 1

            opinions_after += len(new_ops)
            text = record["review_text"]
            flags = detect_noise_flags(rid, text, bilingual_ids)
            if flags:
                flagged.append((rid, flags))

            rows.append(
                {
                    "review_id": rid,
                    "review_text": text,
                    "opinions": new_ops,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for item in rows:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "records": len(rows),
        "wl_dropped": wl_dropped,
        "opinions_before": opinions_before,
        "opinions_after": opinions_after,
        "dedup_removed": dedup_removed,
        "removed_by_aspect": dict(removed_by_aspect),
        "kept_by_aspect": dict(kept_by_aspect),
        "kept_by_sentiment": dict(kept_by_sentiment),
        "became_empty": became_empty,
        "total_empty_after": total_empty_after,
        "flagged": flagged,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter aspects, deduplicate (aspect, sentiment) per review, drop wl reviews, and flag noise."
    )
    parser.add_argument(
        "--formatted-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted"),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_dedup"),
    )
    parser.add_argument(
        "--drop-aspects",
        nargs="+",
        default=sorted(DEFAULT_DROP_ASPECTS),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    drop_set = set(args.drop_aspects)

    for filename in ("train_850.jsonl", "dev_150.jsonl"):
        src = args.formatted_dir / filename
        dst = args.output_dir / filename
        wl_ids, bilingual_ids = load_raw_metadata(args.raw_dir / filename)
        stats = filter_formatted_file(src, dst, drop_set, wl_ids, bilingual_ids)

        print(f"=== {filename} -> {dst} ===")
        print(f"  Records kept       : {stats['records']} (wl dropped: {stats['wl_dropped']})")
        print(f"  Opinions           : {stats['opinions_before']} -> {stats['opinions_after']} (dedup removed: {stats['dedup_removed']})")
        print(f"  Removed by aspect  : {stats['removed_by_aspect']}")
        print(f"  Kept by aspect     : {stats['kept_by_aspect']}")
        print(f"  Kept by sentiment  : {stats['kept_by_sentiment']}")
        print(f"  Became []          : {stats['became_empty']} (total []: {stats['total_empty_after']})")
        print(f"  Flagged for review : {len(stats['flagged'])}")
        for rid, flags in stats["flagged"]:
            print(f"    - {rid}: {', '.join(flags)}")


if __name__ == "__main__":
    main()