from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\ufeff]")
BBCODE_URL_NAMED_RE = re.compile(r"\[url=([^\]]+)\](.*?)\[/url\]", re.I | re.S)
BBCODE_IMG_RE = re.compile(r"\[img\].*?\[/img\]", re.I | re.S)
BBCODE_HR_RE = re.compile(r"\[hr\](?:\[/hr\])?", re.I)
BBCODE_BULLET_RE = re.compile(r"\[\*\]\s*")
BBCODE_TAG_RE = re.compile(
    r"\[/?(?:h[1-6]|b|i|u|strike|spoiler|noparse|url|list|quote|code|table|tr|th|td|olist)(?:=[^\]]*)?\]",
    re.I,
)
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.I)
DECORATIVE_LINE_RE = re.compile(r"(?m)^[ \t]*[\u2500-\u257f\u2580-\u259f=\-*_~#+]{5,}[ \t]*$")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
SEGMENT_SPLIT_RE = re.compile(r"(?:[.!?][\"\u201d\u2019\']*\s+|[\r\n]+)")
BRAILLE_BOX_RE = re.compile(r"[\u2500-\u259f\u2800-\u28ff]")
NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
)
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
ALNUM_RE = re.compile(r"[A-Za-z0-9]")
CHECKBOX_RE = re.compile(r"(?:[\u2610\u2611\u2612\u2705\u274c\u2b1c\u2b1b\u25a1\u25a0]|---\{|^\s*\[[xX\u2713\u2714\s]\])", re.M)
LATIN_WORD_RE = re.compile(r"[a-zA-Z\u00c0-\u024f\u1e00-\u1eff']+")

EN_STOPWORDS = {
    "the", "and", "is", "to", "of", "it", "in", "for", "this", "that", "with", "you", "but",
    "are", "have", "not", "was", "game", "play", "on", "my", "as", "so", "if", "be", "all",
    "like", "just", "good", "great", "fun", "story", "best", "they", "from", "one", "your",
    "really", "very", "more", "time", "can", "will", "about", "get", "would", "what", "when",
}

NON_EN_LATIN_VOCABS = {
    "es": {"que", "los", "las", "una", "para", "pero", "muy", "como", "más", "mas", "juego", "esta", "todo", "porque", "tiene", "historia", "este", "sin", "también", "mejor"},
    "pt": {"que", "uma", "para", "muito", "jogo", "com", "não", "nao", "mais", "como", "isso", "mas", "você", "voce", "tudo", "história", "historia", "bom", "pelo", "também"},
    "fr": {"les", "des", "une", "pour", "mais", "très", "tres", "avec", "pas", "est", "jeu", "dans", "plus", "cette", "tout", "bien", "sont", "aussi", "fait", "même"},
    "de": {"und", "die", "der", "das", "ist", "nicht", "ein", "eine", "mit", "aber", "spiel", "sehr", "auch", "für", "fur", "noch", "auf", "wenn", "man", "sind"},
    "tr": {"bir", "çok", "cok", "ama", "için", "icin", "oyun", "ve", "bu", "daha", "gibi", "kadar", "var", "değil", "degil", "oyunu", "güzel", "guzel", "ben", "ile"},
    "pl": {"jest", "nie", "ale", "się", "sie", "bardzo", "gra", "gry", "tylko", "przez", "jak", "tego", "można", "mozna", "wszystko", "jako", "które", "ktore", "jeszcze"},
    "vi": {"không", "khong", "nhưng", "nhung", "rất", "rat", "của", "cua", "cho", "một", "mot", "này", "nay", "nhiều", "nhieu", "chơi", "choi", "những", "được", "thì", "như"},
    "it": {"che", "non", "per", "una", "con", "molto", "gioco", "sono", "come", "anche", "tutto", "della", "questo", "storia", "dopo", "sempre", "bello", "degli"},
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def percentile(sorted_values: list[int], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = (len(sorted_values) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo))


def replace_named_url(match: re.Match[str]) -> str:
    inner = match.group(2).strip()
    if not inner or URL_RE.fullmatch(inner):
        return ""
    return inner


def clean_text(raw_text: str) -> tuple[str, dict[str, bool]]:
    text = raw_text or ""
    has_bbcode = bool(
        BBCODE_URL_NAMED_RE.search(text)
        or BBCODE_IMG_RE.search(text)
        or BBCODE_HR_RE.search(text)
        or BBCODE_BULLET_RE.search(text)
        or BBCODE_TAG_RE.search(text)
    )
    has_url = bool(URL_RE.search(text) or BBCODE_URL_NAMED_RE.search(text))
    is_checkbox = len(CHECKBOX_RE.findall(text)) >= 3

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = BBCODE_URL_NAMED_RE.sub(replace_named_url, cleaned)
    cleaned = BBCODE_IMG_RE.sub("", cleaned)
    cleaned = BBCODE_HR_RE.sub("\n", cleaned)
    cleaned = BBCODE_BULLET_RE.sub("\n- ", cleaned)
    cleaned = BBCODE_TAG_RE.sub("", cleaned)
    cleaned = URL_RE.sub("", cleaned)
    cleaned = DECORATIVE_LINE_RE.sub("\n", cleaned)

    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()

    flags = {
        "has_bbcode": has_bbcode,
        "has_url": has_url,
        "is_checkbox_template": is_checkbox,
    }
    return cleaned, flags


def detect_non_english_latin(text: str) -> str | None:
    words = LATIN_WORD_RE.findall(text.lower())
    if len(words) < 6:
        return None
    counts = Counter(words)
    en_hits = sum(counts[w] for w in EN_STOPWORDS)
    best_lang = None
    best_hits = 0
    for lang, vocab in NON_EN_LATIN_VOCABS.items():
        hits = sum(counts[w] for w in vocab)
        if hits > best_hits:
            best_lang = lang
            best_hits = hits
    if best_hits >= 3 and best_hits > en_hits * 1.5:
        return best_lang
    return None


def classify_review_quality(raw_text: str, cleaned_text: str, flags: dict[str, bool]) -> tuple[str, str | None, str | None]:
    if not (raw_text or "").strip():
        return "exclude", "empty", None
    if not cleaned_text:
        return "exclude", "url_only" if flags["has_url"] else "markup_only", None

    braille_box_count = len(BRAILLE_BOX_RE.findall(raw_text))
    latin_words = LATIN_WORD_RE.findall(cleaned_text)
    if braille_box_count >= 20 and len(latin_words) < 5:
        return "exclude", "ascii_braille_art", None

    non_latin_count = len(NON_LATIN_SCRIPT_RE.findall(cleaned_text))
    latin_count = len(LATIN_LETTER_RE.findall(cleaned_text))
    if (non_latin_count >= 1 and latin_count == 0) or (non_latin_count >= 3 and non_latin_count > latin_count):
        return "exclude", "non_english_script", "non_latin"

    detected_lang = detect_non_english_latin(cleaned_text)
    if detected_lang is not None:
        return "exclude", "non_english_latin", detected_lang

    if not ALNUM_RE.search(cleaned_text):
        return "exclude", "no_alphanumeric", None

    return "keep", None, "en"


def segment_text(text: str) -> list[dict[str, Any]]:
    cuts = [0] + [m.end() for m in SEGMENT_SPLIT_RE.finditer(text)] + [len(text)]
    result = []
    for start, end in zip(cuts, cuts[1:]):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            result.append({"segment_id": len(result), "start": start, "end": end, "text": text[start:end]})
    return result


def normalize_dup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()


def assign_leak_free_splits(
    clean_rows: list[dict[str, Any]],
    seed: int = 42,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[tuple[str, str], str]:
    assignments: dict[tuple[str, str], str] = {}
    in_domain_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in clean_rows:
        rkey = (row["game_id"], row["review_id"])
        if row.get("role") == "unseen_test":
            assignments[rkey] = "unseen_test"
        else:
            in_domain_groups[row["dup_group_id"]].append(row)

    by_primary_game: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for gid, members in sorted(in_domain_groups.items()):
        primary_game = Counter(m["game_id"] for m in members).most_common(1)[0][0]
        by_primary_game[primary_game].append((gid, members))

    rng = random.Random(seed)
    for game_id in sorted(by_primary_game):
        game_groups = list(by_primary_game[game_id])
        rng.shuffle(game_groups)
        total_rows = sum(len(members) for _, members in game_groups)
        target_test = round(total_rows * test_ratio)
        target_dev = round(total_rows * dev_ratio)

        counts = {"test": 0, "dev": 0, "train": 0}
        for _, members in game_groups:
            if counts["test"] < target_test:
                split = "test"
            elif counts["dev"] < target_dev:
                split = "dev"
            else:
                split = "train"
            counts[split] += len(members)
            for row in members:
                assignments[(row["game_id"], row["review_id"])] = split

    return assignments


def preprocess_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    raw_rows = read_jsonl(input_path)
    seen_keys: set[tuple[str, str]] = set()
    deduped_input: list[dict[str, Any]] = []
    input_dup_ids = 0

    for row in raw_rows:
        key = (str(row["game_id"]), str(row["review_id"]))
        if key in seen_keys:
            input_dup_ids += 1
            continue
        seen_keys.add(key)
        deduped_input.append(row)

    clean_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    dup_key_to_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in deduped_input:
        raw_text = row.get("review_text", "") or ""
        cleaned_text, flags = clean_text(raw_text)
        status, reason, detected_lang = classify_review_quality(raw_text, cleaned_text, flags)

        clean_words = cleaned_text.split() if cleaned_text else []
        enriched = dict(row)
        enriched["text_clean"] = cleaned_text
        enriched["clean_word_count"] = len(clean_words)
        enriched["clean_char_count"] = len(cleaned_text)
        enriched["has_bbcode"] = flags["has_bbcode"]
        enriched["has_url"] = flags["has_url"]
        enriched["is_checkbox_template"] = flags["is_checkbox_template"]
        enriched["is_short_review"] = 0 < len(clean_words) <= 5
        enriched["detected_language"] = detected_lang
        enriched["filter_status"] = status
        enriched["filter_reason"] = reason

        if status == "exclude":
            exclusion_counts[str(reason)] += 1
            excluded_rows.append(enriched)
        else:
            norm_key = normalize_dup_key(cleaned_text)
            dup_group_id = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:12]
            enriched["dup_group_id"] = dup_group_id
            dup_key_to_rows[dup_group_id].append(enriched)
            clean_rows.append(enriched)

    for dup_group_id, members in dup_key_to_rows.items():
        group_size = len(members)
        for row in members:
            row["dup_group_size"] = group_size
            row["is_duplicate_text"] = group_size > 1

    split_map = assign_leak_free_splits(clean_rows, seed=seed)
    segments_rows: list[dict[str, Any]] = []

    for row in clean_rows:
        rkey = (str(row["game_id"]), str(row["review_id"]))
        split = split_map[rkey]
        row["split"] = split
        segs = segment_text(row["text_clean"])
        row["segment_count"] = len(segs)
        for seg in segs:
            segments_rows.append(
                {
                    "game_id": row["game_id"],
                    "review_id": row["review_id"],
                    "split": split,
                    "segment_id": seg["segment_id"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                }
            )

    split_dup_sets: dict[str, set[str]] = defaultdict(set)
    for row in clean_rows:
        if row["split"] in {"train", "dev", "test"}:
            split_dup_sets[row["split"]].add(row["dup_group_id"])
    assert not (split_dup_sets["train"] & split_dup_sets["dev"])
    assert not (split_dup_sets["train"] & split_dup_sets["test"])
    assert not (split_dup_sets["dev"] & split_dup_sets["test"])

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "reviews_clean.jsonl", clean_rows)
    write_jsonl(output_dir / "reviews_excluded.jsonl", excluded_rows)
    write_jsonl(output_dir / "reviews_segments.jsonl", segments_rows)

    by_game_report: list[dict[str, Any]] = []
    game_ids = sorted({str(r["game_id"]) for r in deduped_input})
    for gid in game_ids:
        g_raw = [r for r in deduped_input if str(r["game_id"]) == gid]
        g_clean = [r for r in clean_rows if str(r["game_id"]) == gid]
        g_excl = [r for r in excluded_rows if str(r["game_id"]) == gid]
        lengths = sorted(r["clean_word_count"] for r in g_clean)
        seg_counts = sorted(r["segment_count"] for r in g_clean)
        by_game_report.append(
            {
                "game_id": gid,
                "game_name": g_raw[0].get("game_name", ""),
                "role": g_raw[0].get("role", ""),
                "input_reviews": len(g_raw),
                "kept_reviews": len(g_clean),
                "excluded_reviews": len(g_excl),
                "excluded_by_reason": dict(Counter(r["filter_reason"] for r in g_excl)),
                "kept_pct": round(100 * len(g_clean) / len(g_raw), 2) if g_raw else None,
                "short_reviews_le_5_words": sum(1 for r in g_clean if r["is_short_review"]),
                "bbcode_cleaned": sum(1 for r in g_clean if r["has_bbcode"]),
                "url_stripped": sum(1 for r in g_clean if r["has_url"]),
                "checkbox_templates": sum(1 for r in g_clean if r["is_checkbox_template"]),
                "duplicate_text_rows": sum(1 for r in g_clean if r["is_duplicate_text"]),
                "median_clean_words": percentile(lengths, 0.5),
                "p90_clean_words": percentile(lengths, 0.9),
                "total_segments": sum(seg_counts),
                "median_segments": percentile(seg_counts, 0.5),
                "splits": dict(Counter(r["split"] for r in g_clean)),
            }
        )

    report = {
        "generated_at": utc_now_iso(),
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "seed": seed,
        "totals": {
            "raw_input_rows": len(raw_rows),
            "duplicate_id_rows_removed": input_dup_ids,
            "unique_input_reviews": len(deduped_input),
            "kept_clean_reviews": len(clean_rows),
            "excluded_reviews": len(excluded_rows),
            "kept_pct": round(100 * len(clean_rows) / len(deduped_input), 2) if deduped_input else None,
            "total_segments": len(segments_rows),
            "duplicate_text_groups": sum(1 for v in dup_key_to_rows.values() if len(v) > 1),
            "duplicate_text_rows": sum(len(v) for v in dup_key_to_rows.values() if len(v) > 1),
        },
        "excluded_by_reason": dict(exclusion_counts),
        "splits": dict(Counter(r["split"] for r in clean_rows)),
        "leakage_checks": {
            "train_dev_dup_overlap": 0,
            "train_test_dup_overlap": 0,
            "dev_test_dup_overlap": 0,
            "unseen_test_games": sorted({r["game_id"] for r in clean_rows if r["split"] == "unseen_test"}),
        },
        "games": by_game_report,
    }
    write_json(output_dir / "preprocess_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/steam_absa_8games_v1/reviews_all.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/clean/steam_absa_8games_v1"),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = preprocess_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        f"Preprocessed {report['totals']['unique_input_reviews']} reviews -> "
        f"{report['totals']['kept_clean_reviews']} clean, {report['totals']['excluded_reviews']} excluded, "
        f"{report['totals']['total_segments']} segments -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()