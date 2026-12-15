from __future__ import annotations

import argparse
import json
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
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def extract_pairs(
    opinions: Any,
    strict_schema: bool = False,
) -> tuple[set[tuple[str, str]], int, int]:
    """Return unique valid (aspect, sentiment) pairs plus counts of invalid items & duplicates."""
    if not isinstance(opinions, list):
        return set(), 1, 0

    valid_pairs: set[tuple[str, str]] = set()
    invalid_items = 0
    duplicate_items = 0

    for op in opinions:
        if not isinstance(op, dict):
            invalid_items += 1
            continue
        asp = str(op.get("aspect", "")).strip().lower()
        sent = str(op.get("sentiment", "")).strip().lower()
        if asp not in ALLOWED_ASPECTS or sent not in ALLOWED_SENTIMENTS:
            invalid_items += 1
            if strict_schema:
                raise ValueError(f"Out-of-schema prediction: ({asp!r}, {sent!r})")
            continue
        pair = (asp, sent)
        if pair in valid_pairs:
            duplicate_items += 1
        valid_pairs.add(pair)

    return valid_pairs, invalid_items, duplicate_items


def safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def prf1(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2 * p * r, p + r)
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def evaluate(
    gold_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    strict_ids: bool = True,
    strict_schema: bool = False,
) -> dict[str, Any]:
    gold_by_id: dict[str, set[tuple[str, str]]] = {}
    for row in gold_rows:
        rid = str(row["review_id"])
        if rid in gold_by_id:
            raise ValueError(f"Duplicate review_id in gold file: {rid}")
        pairs, _, _ = extract_pairs(row.get("opinions", []), strict_schema=True)
        gold_by_id[rid] = pairs

    pred_by_id: dict[str, set[tuple[str, str]]] = {}
    invalid_records = 0
    invalid_opinion_items = 0
    duplicate_pred_items = 0
    records_with_invalid = 0

    for row in pred_rows:
        if "review_id" not in row:
            invalid_records += 1
            continue
        rid = str(row["review_id"])
        if rid in pred_by_id:
            raise ValueError(f"Duplicate review_id in prediction file: {rid}")
        if row.get("parse_error"):
            invalid_records += 1
        pairs, inv_cnt, dup_cnt = extract_pairs(
            row.get("opinions", []),
            strict_schema=strict_schema,
        )
        if inv_cnt > 0:
            records_with_invalid += 1
        invalid_opinion_items += inv_cnt
        duplicate_pred_items += dup_cnt
        pred_by_id[rid] = pairs

    missing_ids = sorted(set(gold_by_id) - set(pred_by_id))
    extra_ids = sorted(set(pred_by_id) - set(gold_by_id))
    if strict_ids and (missing_ids or extra_ids):
        raise ValueError(
            f"review_id mismatch! missing={len(missing_ids)} (e.g. {missing_ids[:5]}), "
            f"extra={len(extra_ids)} (e.g. {extra_ids[:5]})"
        )

    tp_pair: Counter[tuple[str, str]] = Counter()
    fp_pair: Counter[tuple[str, str]] = Counter()
    fn_pair: Counter[tuple[str, str]] = Counter()

    tp_asp: Counter[str] = Counter()
    fp_asp: Counter[str] = Counter()
    fn_asp: Counter[str] = Counter()

    exact_review_matches = 0
    gold_empty_total = 0
    gold_empty_correct = 0
    gold_empty_hallucinated_opinions = 0
    gold_nonempty_total = 0
    gold_nonempty_predicted_empty = 0

    for rid, g_pairs in gold_by_id.items():
        p_pairs = pred_by_id.get(rid, set())

        if g_pairs == p_pairs:
            exact_review_matches += 1

        if not g_pairs:
            gold_empty_total += 1
            if not p_pairs:
                gold_empty_correct += 1
            else:
                gold_empty_hallucinated_opinions += len(p_pairs)
        else:
            gold_nonempty_total += 1
            if not p_pairs:
                gold_nonempty_predicted_empty += 1

        for pair in g_pairs & p_pairs:
            tp_pair[pair] += 1
        for pair in p_pairs - g_pairs:
            fp_pair[pair] += 1
        for pair in g_pairs - p_pairs:
            fn_pair[pair] += 1

        g_aspects = {a for a, _ in g_pairs}
        p_aspects = {a for a, _ in p_pairs}
        for asp in g_aspects & p_aspects:
            tp_asp[asp] += 1
        for asp in p_aspects - g_aspects:
            fp_asp[asp] += 1
        for asp in g_aspects - p_aspects:
            fn_asp[asp] += 1

    # Micro (aspect, sentiment)
    total_tp = sum(tp_pair.values())
    total_fp = sum(fp_pair.values())
    total_fn = sum(fn_pair.values())
    micro_metrics = prf1(total_tp, total_fp, total_fn)

    # Per (aspect, sentiment) class metrics
    per_pair_metrics: dict[str, dict[str, Any]] = {}
    all_classes_3 = [(a, s) for a in ALLOWED_ASPECTS for s in ALLOWED_SENTIMENTS]
    all_classes_2 = [(a, s) for a in ALLOWED_ASPECTS for s in ("positive", "negative")]

    for a, s in all_classes_3:
        key = f"{a}__{s}"
        per_pair_metrics[key] = prf1(tp_pair[(a, s)], fp_pair[(a, s)], fn_pair[(a, s)])

    # Macro-F1 across all 18 classes, active classes (support > 0), and binary pos/neg
    macro_f1_all18 = round(
        sum(per_pair_metrics[f"{a}__{s}"]["f1"] for a, s in all_classes_3) / len(all_classes_3),
        4,
    )
    active_3 = [
        per_pair_metrics[f"{a}__{s}"]["f1"]
        for a, s in all_classes_3
        if per_pair_metrics[f"{a}__{s}"]["support"] > 0
    ]
    macro_f1_active = round(safe_div(sum(active_3), len(active_3)), 4)

    macro_f1_pos_neg = round(
        sum(per_pair_metrics[f"{a}__{s}"]["f1"] for a, s in all_classes_2) / len(all_classes_2),
        4,
    )

    # Per-aspect (aspect, sentiment) micro-F1 & aspect-only detection F1
    per_aspect_joint: dict[str, dict[str, Any]] = {}
    per_aspect_detection: dict[str, dict[str, Any]] = {}
    for asp in ALLOWED_ASPECTS:
        a_tp = sum(tp_pair[(asp, s)] for s in ALLOWED_SENTIMENTS)
        a_fp = sum(fp_pair[(asp, s)] for s in ALLOWED_SENTIMENTS)
        a_fn = sum(fn_pair[(asp, s)] for s in ALLOWED_SENTIMENTS)
        per_aspect_joint[asp] = prf1(a_tp, a_fp, a_fn)
        per_aspect_detection[asp] = prf1(tp_asp[asp], fp_asp[asp], fn_asp[asp])

    # Aspect-only micro-F1
    aspect_only_micro = prf1(
        sum(tp_asp.values()),
        sum(fp_asp.values()),
        sum(fn_asp.values()),
    )

    total_reviews = len(gold_by_id)
    valid_records = total_reviews - invalid_records - records_with_invalid

    return {
        "summary": {
            "total_reviews": total_reviews,
            "exact_review_match": round(safe_div(exact_review_matches, total_reviews), 4),
            "micro_f1": micro_metrics["f1"],
            "micro_precision": micro_metrics["precision"],
            "micro_recall": micro_metrics["recall"],
            "macro_f1_active_classes": macro_f1_active,
            "macro_f1_all_18_classes": macro_f1_all18,
            "macro_f1_pos_neg_12_classes": macro_f1_pos_neg,
            "aspect_only_micro_f1": aspect_only_micro["f1"],
        },
        "counts": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "gold_opinions": total_tp + total_fn,
            "pred_opinions": total_tp + total_fp,
        },
        "empty_review_analysis": {
            "gold_empty_reviews": gold_empty_total,
            "predicted_empty_correctly": gold_empty_correct,
            "empty_exact_rate": round(safe_div(gold_empty_correct, gold_empty_total), 4),
            "hallucination_rate_on_empty": round(
                safe_div(gold_empty_total - gold_empty_correct, gold_empty_total), 4
            ),
            "hallucinated_opinions_on_empty": gold_empty_hallucinated_opinions,
            "gold_nonempty_reviews": gold_nonempty_total,
            "missed_all_opinions_rate": round(
                safe_div(gold_nonempty_predicted_empty, gold_nonempty_total), 4
            ),
        },
        "schema_health": {
            "missing_review_ids": len(missing_ids),
            "extra_review_ids": len(extra_ids),
            "valid_record_rate": round(safe_div(valid_records, total_reviews), 4),
            "invalid_records": invalid_records,
            "records_with_invalid_items": records_with_invalid,
            "invalid_opinion_items": invalid_opinion_items,
            "duplicate_pred_items": duplicate_pred_items,
        },
        "per_aspect_joint_f1": per_aspect_joint,
        "per_aspect_detection_f1": per_aspect_detection,
        "per_pair_f1": per_pair_metrics,
    }


def print_report(report: dict[str, Any], model_name: str = "") -> None:
    s = report["summary"]
    c = report["counts"]
    e = report["empty_review_analysis"]
    h = report["schema_health"]

    header = f"=== ABSA Evaluation Report{f' [{model_name}]' if model_name else ''} ==="
    print(header)
    print(f"Reviews evaluated           : {s['total_reviews']}")
    print(
        f"Micro (Aspect+Sentiment)    : F1={s['micro_f1']:.4f} | "
        f"P={s['micro_precision']:.4f} | R={s['micro_recall']:.4f} "
        f"(TP={c['tp']}, FP={c['fp']}, FN={c['fn']})"
    )
    print(f"Macro-F1 (active classes)   : {s['macro_f1_active_classes']:.4f}")
    print(f"Macro-F1 (pos/neg 12 cls)   : {s['macro_f1_pos_neg_12_classes']:.4f}")
    print(f"Macro-F1 (all 18 classes)   : {s['macro_f1_all_18_classes']:.4f}")
    print(f"Aspect-only Micro-F1        : {s['aspect_only_micro_f1']:.4f}")
    print(f"Exact Review Match          : {s['exact_review_match']:.4f}")
    print()
    print("--- Empty Review / Hallucination Check ---")
    print(
        f"Gold empty reviews          : {e['predicted_empty_correctly']}/{e['gold_empty_reviews']} "
        f"exact empty ({e['empty_exact_rate']:.4f}) | "
        f"hallucination rate={e['hallucination_rate_on_empty']:.4f} "
        f"(+{e['hallucinated_opinions_on_empty']} spurious opinions)"
    )
    print(
        f"Gold non-empty -> pred []   : {e['missed_all_opinions_rate']:.4f}"
    )
    print()
    print("--- Per-Aspect Joint (Aspect + Sentiment) F1 ---")
    print(f"{'aspect':<20} {'P':>7} {'R':>7} {'F1':>7} {'supp':>6} {'det_F1':>8}")
    for asp in ALLOWED_ASPECTS:
        jm = report["per_aspect_joint_f1"][asp]
        dm = report["per_aspect_detection_f1"][asp]
        print(
            f"{asp:<20} {jm['precision']:>7.4f} {jm['recall']:>7.4f} "
            f"{jm['f1']:>7.4f} {jm['support']:>6} {dm['f1']:>8.4f}"
        )

    if (
        h["invalid_records"] > 0
        or h["invalid_opinion_items"] > 0
        or h["duplicate_pred_items"] > 0
        or h["missing_review_ids"] > 0
    ):
        print()
        print("--- Schema / Format Warnings ---")
        print(json.dumps(h, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified evaluation script for Steam Game ABSA (6 aspects, review-level unique pairs)."
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/dev_150.jsonl"),
        help="Path to gold JSONL file.",
    )
    parser.add_argument(
        "--pred",
        type=Path,
        required=True,
        help="Path to model prediction JSONL file.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="",
        help="Optional model label shown in report header.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to save full JSON metrics report.",
    )
    parser.add_argument(
        "--allow-partial-ids",
        action="store_true",
        help="Allow missing/extra review_ids instead of raising an error.",
    )
    parser.add_argument(
        "--strict-schema",
        action="store_true",
        help="Raise an error immediately if prediction contains out-of-schema aspect/sentiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_rows = load_jsonl(args.gold)
    pred_rows = load_jsonl(args.pred)
    report = evaluate(
        gold_rows=gold_rows,
        pred_rows=pred_rows,
        strict_ids=not args.allow_partial_ids,
        strict_schema=args.strict_schema,
    )
    print_report(report, model_name=args.model_name)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\nSaved JSON report to: {args.out_json}")


if __name__ == "__main__":
    main()