from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("data/labeled/steam_absa_1k_v1")
FMT_DIR = BASE / "formatted"


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarize(name: str, rows: list[dict], seg_rows: list[dict]) -> None:
    review_counts: Counter[str] = Counter()
    opinion_counts: Counter[str] = Counter()
    opinion_sent: dict[str, Counter[str]] = defaultdict(Counter)
    seg_counts: Counter[str] = Counter()

    for r in rows:
        seen_aspects = set()
        for op in r.get("opinions", []):
            asp = op["aspect"]
            sent = op["sentiment"]
            opinion_counts[asp] += 1
            opinion_sent[asp][sent] += 1
            seen_aspects.add(asp)
        for asp in seen_aspects:
            review_counts[asp] += 1

    for s in seg_rows:
        seen_seg_aspects = {lbl["aspect"] for lbl in s.get("labels", [])}
        for asp in seen_seg_aspects:
            seg_counts[asp] += 1

    all_aspects = sorted(
        set(review_counts) | set(opinion_counts) | set(seg_counts),
        key=lambda a: (-review_counts[a], a),
    )
    print(f"=== {name} (total_reviews={len(rows)}, total_segments={len(seg_rows)}) ===")
    print(f"{'aspect':<22} {'reviews':>8} {'segments':>9} {'opinions':>9} {'pos':>6} {'neg':>6} {'neu':>6}")
    for asp in all_aspects:
        sc = opinion_sent[asp]
        print(
            f"{asp:<22} {review_counts[asp]:>8} {seg_counts[asp]:>9} {opinion_counts[asp]:>9} "
            f"{sc['positive']:>6} {sc['negative']:>6} {sc['neutral']:>6}"
        )
    print()


def main() -> None:
    train_rows = load_jsonl(FMT_DIR / "train_850.jsonl")
    dev_rows = load_jsonl(FMT_DIR / "dev_150.jsonl")
    all_segs = load_jsonl(BASE / "segments_labeled_1k.jsonl")
    train_segs = [s for s in all_segs if s["split"] == "train"]
    dev_segs = [s for s in all_segs if s["split"] == "dev"]

    summarize("train_850", train_rows, train_segs)
    summarize("dev_150", dev_rows, dev_segs)


if __name__ == "__main__":
    main()
