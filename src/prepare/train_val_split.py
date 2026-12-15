from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_ASPECTS = (
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
)
ALLOWED_SENTIMENTS = ("positive", "negative", "neutral")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_row_labels(row: dict[str, Any]) -> set[str]:
    """Build multi-label set for stratification, including empty-review & long-review tags."""
    ops = row.get("opinions", [])
    labels: set[str] = set()
    if not ops:
        labels.add("__EMPTY__")
    else:
        for op in ops:
            asp = op["aspect"].strip().lower()
            sent = op["sentiment"].strip().lower()
            labels.add(f"{asp}__{sent}")
    if len(row["review_text"].split()) > 380:
        labels.add("__LONG__")
    return labels


def iterative_stratified_split(
    rows: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Pure-Python iterative stratification (Sechidis et al., 2011) for multi-label data.
    Keeps rare (aspect, sentiment) pairs, empty reviews, and long reviews balanced
    across train and validation without requiring external packages.
    """
    rng = random.Random(seed)
    n = len(rows)
    n_val_target = round(n * val_ratio)
    n_train_target = n - n_val_target

    row_labels = [get_row_labels(r) for r in rows]
    unassigned = set(range(n))

    label_counts: Counter[str] = Counter()
    for lbls in row_labels:
        for lbl in lbls:
            label_counts[lbl] += 1

    # Desired counts per split: index 0 = train, index 1 = val
    desired_total = [float(n_train_target), float(n_val_target)]
    desired_per_label: dict[str, list[float]] = {
        lbl: [cnt * (1.0 - val_ratio), cnt * val_ratio]
        for lbl, cnt in label_counts.items()
    }

    split_indices: list[list[int]] = [[], []]

    while unassigned:
        # Count remaining examples for each label
        rem_by_label: dict[str, list[int]] = {}
        for idx in unassigned:
            for lbl in row_labels[idx]:
                rem_by_label.setdefault(lbl, []).append(idx)

        # Pick the rarest remaining label (tie-break randomly with fixed seed)
        min_count = min(len(v) for v in rem_by_label.values())
        rarest_labels = [lbl for lbl, v in rem_by_label.items() if len(v) == min_count]
        rng.shuffle(rarest_labels)
        chosen_label = rarest_labels[0]

        candidates = list(rem_by_label[chosen_label])
        rng.shuffle(candidates)

        for idx in candidates:
            if idx not in unassigned:
                continue
            des = desired_per_label[chosen_label]
            # Pick split with larger remaining desire for this label
            if des[1] > des[0]:
                target_split = 1
            elif des[0] > des[1]:
                target_split = 0
            else:
                # Tie-break by larger overall remaining capacity, then random
                if desired_total[1] > desired_total[0]:
                    target_split = 1
                elif desired_total[0] > desired_total[1]:
                    target_split = 0
                else:
                    target_split = rng.choice([0, 1])

            split_indices[target_split].append(idx)
            unassigned.remove(idx)
            desired_total[target_split] -= 1.0
            for lbl in row_labels[idx]:
                desired_per_label[lbl][target_split] -= 1.0

    # Preserve deterministic order by original index
    train_rows = [rows[i] for i in sorted(split_indices[0])]
    val_rows = [rows[i] for i in sorted(split_indices[1])]
    return train_rows, val_rows


def summarize_split(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    aspect_counts: Counter[str] = Counter()
    sent_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    empty_cnt = 0
    long_cnt = 0

    for r in rows:
        ops = r.get("opinions", [])
        if not ops:
            empty_cnt += 1
        if len(r["review_text"].split()) > 380:
            long_cnt += 1
        for op in ops:
            a, s = op["aspect"], op["sentiment"]
            aspect_counts[a] += 1
            sent_counts[s] += 1
            pair_counts[(a, s)] += 1

    return {
        "name": name,
        "total": len(rows),
        "empty": empty_cnt,
        "long_gt_380w": long_cnt,
        "aspects": dict(aspect_counts),
        "sentiments": dict(sent_counts),
        "pairs": {f"{a}__{s}": c for (a, s), c in pair_counts.items()},
    }


def print_comparison(train_stats: dict[str, Any], val_stats: dict[str, Any]) -> None:
    t_n = train_stats["total"]
    v_n = val_stats["total"]
    tot = t_n + v_n

    print("=== Train / Val Stratified Split Summary ===")
    print(f"Total rows : {tot} -> Train={t_n} ({t_n/tot*100:.1f}%) | Val={v_n} ({v_n/tot*100:.1f}%)")
    print(
        f"Empty []   : Train={train_stats['empty']} ({train_stats['empty']/t_n*100:.1f}%) | "
        f"Val={val_stats['empty']} ({val_stats['empty']/v_n*100:.1f}%)"
    )
    print(
        f"Long >380w : Train={train_stats['long_gt_380w']} ({train_stats['long_gt_380w']/t_n*100:.1f}%) | "
        f"Val={val_stats['long_gt_380w']} ({val_stats['long_gt_380w']/v_n*100:.1f}%)"
    )
    print()
    print(f"{'Aspect':<20} {'Train':>7} {'Val':>7} {'Val%':>7}")
    for asp in ALLOWED_ASPECTS:
        tc = train_stats["aspects"].get(asp, 0)
        vc = val_stats["aspects"].get(asp, 0)
        pct = vc / (tc + vc) * 100 if (tc + vc) else 0.0
        print(f"{asp:<20} {tc:>7} {vc:>7} {pct:>6.1f}%")
    print()
    print(f"{'Sentiment':<20} {'Train':>7} {'Val':>7} {'Val%':>7}")
    for sent in ALLOWED_SENTIMENTS:
        tc = train_stats["sentiments"].get(sent, 0)
        vc = val_stats["sentiments"].get(sent, 0)
        pct = vc / (tc + vc) * 100 if (tc + vc) else 0.0
        print(f"{sent:<20} {tc:>7} {vc:>7} {pct:>6.1f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a fixed multi-label stratified Train/Val split for Steam ABSA."
    )
    parser.add_argument(
        "--train-input",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/train_850.jsonl"),
        help="Path to cleaned train_850.jsonl.",
    )
    parser.add_argument(
        "--test-file",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/dev_150.jsonl"),
        help="Path to frozen test file for zero-leakage sanity check.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/splits"),
        help="Directory to save train.jsonl, val.jsonl, and split_ids.json.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation ratio (default: 0.15 -> ~710 train / ~126 val).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.train_input)
    train_rows, val_rows = iterative_stratified_split(
        rows=rows,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    train_ids = {str(r["review_id"]) for r in train_rows}
    val_ids = {str(r["review_id"]) for r in val_rows}
    assert not (train_ids & val_ids), "Overlap between train and val review_ids!"

    if args.test_file.exists():
        test_rows = load_jsonl(args.test_file)
        test_ids = {str(r["review_id"]) for r in test_rows}
        assert not (train_ids & test_ids), "Leakage between train and test!"
        assert not (val_ids & test_ids), "Leakage between val and test!"

    save_jsonl(args.output_dir / "train.jsonl", train_rows)
    save_jsonl(args.output_dir / "val.jsonl", val_rows)

    train_stats = summarize_split("train", train_rows)
    val_stats = summarize_split("val", val_rows)

    meta = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "source": str(args.train_input),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_ids": [str(r["review_id"]) for r in train_rows],
        "val_ids": [str(r["review_id"]) for r in val_rows],
        "stats": {"train": train_stats, "val": val_stats},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "split_ids.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print_comparison(train_stats, val_stats)
    print(f"\nSaved fixed split to: {args.output_dir}")


if __name__ == "__main__":
    main()