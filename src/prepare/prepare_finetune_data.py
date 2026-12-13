from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ASPECTS: list[str] = [
    "gameplay",
    "story",
    "graphics",
    "audio",
    "performance_bugs",
    "ui_ux",
    "online_multiplayer",
    "value_monetization",
    "external_services",
]

SENTIMENTS_3: list[str] = ["positive", "negative", "neutral"]
LABELS_4: list[str] = ["none", "positive", "negative", "neutral"]
LABELS_5: list[str] = ["none", "positive", "negative", "neutral", "mixed"]

NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0370-\u03ff\u0400-\u04ff\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
)
LATIN_WORD_RE = re.compile(r"[a-zA-Z\u00c0-\u024f\u1e00-\u1eff']+")
CHECKBOX_RE = re.compile(
    r"(?:[\u2610\u2611\u2612\u2705\u274c\u2b1c\u2b1b\u25a1\u25a0]|---\{|^\s*\[[xX\u2713\u2714\s]\])",
    re.M,
)

EN_STOPWORDS = {
    "the", "and", "is", "to", "of", "it", "in", "for", "this", "that", "with", "you", "but",
    "are", "have", "not", "was", "game", "play", "on", "my", "as", "so", "if", "be", "all",
    "like", "just", "good", "great", "fun", "story", "best", "they", "from", "one", "your",
    "really", "very", "more", "time", "can", "will", "about", "get", "would", "what", "when",
}

NON_EN_LATIN_VOCABS: dict[str, set[str]] = {
    "es": {"que", "los", "las", "una", "para", "pero", "muy", "como", "más", "mas", "juego", "esta", "todo", "porque", "tiene", "historia", "este", "sin", "también", "mejor"},
    "pt": {"que", "uma", "para", "muito", "jogo", "com", "não", "nao", "mais", "como", "isso", "mas", "você", "voce", "tudo", "história", "historia", "bom", "pelo", "também"},
    "fr": {"les", "des", "une", "pour", "mais", "très", "tres", "avec", "pas", "est", "jeu", "dans", "plus", "cette", "tout", "bien", "sont", "aussi", "fait", "même"},
    "de": {"und", "die", "der", "das", "ist", "nicht", "ein", "eine", "mit", "aber", "spiel", "sehr", "auch", "für", "fur", "noch", "auf", "wenn", "man", "sind", "schade", "dass", "grafik", "immer"},
    "tr": {"bir", "çok", "cok", "ama", "için", "icin", "oyun", "ve", "bu", "daha", "gibi", "kadar", "var", "değil", "degil", "oyunu", "güzel", "guzel", "ben", "ile"},
    "pl": {"jest", "nie", "ale", "się", "sie", "bardzo", "gra", "gry", "tylko", "przez", "jak", "tego", "można", "mozna", "wszystko", "jako", "które", "ktore", "jeszcze"},
    "vi": {"không", "khong", "nhưng", "nhung", "rất", "rat", "của", "cua", "cho", "một", "mot", "này", "nay", "nhiều", "nhieu", "chơi", "choi", "những", "được", "thì", "như"},
    "it": {"che", "non", "per", "una", "con", "molto", "gioco", "sono", "come", "anche", "tutto", "della", "questo", "storia", "dopo", "sempre", "bello", "degli"},
    "id": {"yang", "dan", "tidak", "ini", "untuk", "dengan", "dari", "bisa", "banget", "sekali", "sama", "tapi", "kalau", "aku", "saya", "sudah", "belum", "karena", "sangat"},
}

RARE_ASPECT_KEYWORDS: dict[str, re.Pattern[str]] = {
    "online_multiplayer": re.compile(
        r"\b(?:multiplayer|online|co-?op|servers?|ping|matchmaking|lobb(?:y|ies)|queue(?:s|ing)?|netcode|pvp|ranked|crossplay|teammates?|squad)\b",
        re.I,
    ),
    "external_services": re.compile(
        r"\b(?:launcher|rockstar\s*(?:launcher|social\s*club|account)|ea\s*(?:app|launcher|origin|account)|origin|psn|playstation\s*network|battle\.?net|denuvo|drm|anti-?cheat|third[- ]party\s*(?:account|launcher)|account\s*link(?:ing)?)\b",
        re.I,
    ),
    "ui_ux": re.compile(
        r"\b(?:ui|ux|hud|menus?|inventory|interface|readability|navigation|settings?\s*menu|keybinds?|tooltips?|layout|minimap|map\s*screen|button\s*prompts?)\b",
        re.I,
    ),
    "performance_bugs": re.compile(
        r"\b(?:fps|frame\s*rate|stutter(?:ing|s)?|optimi[sz](?:ation|ed)|performance|runs?\s*(?:great|smooth|well|fine)|smooth(?:ly)?|bug[- ]?free|no\s*(?:bugs?|crashes?|lag))\b",
        re.I,
    ),
    "audio": re.compile(
        r"\b(?:audio|soundtrack|music|ost|voice\s*acting|sound\s*design|voice\s*lines?|mixing)\b",
        re.I,
    ),
}

NEUTRAL_CUE_RE = re.compile(
    r"\b(?:okay|ok\b|decent|average|mediocre|nothing\s+special|hit\s+or\s+miss|mixed\s+feelings?|pros?\s+and\s+cons?|for\s+what\s+it\s+is|passable|serviceable|middle\s+of\s+the\s+road|not\s+bad\s+not\s+great|could\s+be\s+better|fine\s+but)\b",
    re.I,
)

SFT_SYSTEM_PROMPT = (
    "You are an Aspect-Based Sentiment Analysis (ABSA) annotator for Steam game reviews. "
    "Analyze the English review and return a strict JSON object with keys 'status' "
    "('a' if at least one in-scope aspect has sentiment, 'nsa' if general praise/criticism with no specific aspect, "
    "'oos' if only out-of-scope topics like developer attitude or community) and 'aspects' "
    "(mapping only mentioned in-scope aspects from [gameplay, story, graphics, audio, performance_bugs, "
    "ui_ux, online_multiplayer, value_monetization, external_services] to one of 'positive', 'negative', 'neutral', or 'mixed')."
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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


def compute_dup_group_id(text_clean: str) -> str:
    norm = re.sub(r"\s+", " ", (text_clean or "").casefold()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def percentile(values: list[int | float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def aggregate_sentiments(sentiments: set[str]) -> str:
    """Aggregate one or more sentiments for the same aspect into a single polarity."""
    clean = {s for s in sentiments if s in SENTIMENTS_3}
    if not clean:
        return "none"
    if len(clean) == 1:
        return next(iter(clean))
    if "positive" in clean and "negative" in clean:
        return "mixed"
    if "positive" in clean:
        return "positive"
    if "negative" in clean:
        return "negative"
    return "neutral"


def collapse_mixed_to_neutral(label: str) -> str:
    return "neutral" if label == "mixed" else label


def is_non_english_segment(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return False
    non_latin = len(NON_LATIN_SCRIPT_RE.findall(stripped))
    words = [w.casefold() for w in LATIN_WORD_RE.findall(stripped)]
    if non_latin >= 2 and non_latin > len(words):
        return True
    if len(words) < 3:
        return False
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    best_non_en = max(
        (sum(1 for w in words if w in vocab) for vocab in NON_EN_LATIN_VOCABS.values()),
        default=0,
    )
    return best_non_en >= 2 and best_non_en > en_hits


def detect_bilingual_unlabeled_segment_ids(review: dict[str, Any]) -> set[int]:
    """Identify trailing translated/non-English segments left unlabeled in bilingual reviews."""
    segments = review.get("segments", [])
    if not segments:
        return set()

    labeled_seg_ids: set[int] = set()
    for op in review.get("opinions", []):
        for sid in op.get("segment_ids", []):
            labeled_seg_ids.add(int(sid))

    notes = (review.get("notes") or "").casefold()
    is_bilingual_note = "bilingual" in notes or "translation" in notes

    flagged: set[int] = set()
    past_divider = False
    for seg in segments:
        sid = int(seg["segment_id"])
        txt = (seg.get("text") or "").strip()
        if sid in labeled_seg_ids:
            continue
        if is_bilingual_note and re.fullmatch(r"[-=_*~]{3,}", txt):
            past_divider = True
            flagged.add(sid)
            continue
        if past_divider and is_bilingual_note:
            flagged.add(sid)
            continue
        if is_non_english_segment(txt):
            flagged.add(sid)
    return flagged


def review_aspect_map(review: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Return (5-class dict with 'mixed', 4-class dict with 'mixed'->'neutral')."""
    by_aspect: dict[str, set[str]] = defaultdict(set)
    for op in review.get("opinions", []):
        asp = op.get("aspect")
        sent = op.get("sentiment")
        if asp in ASPECTS and sent in SENTIMENTS_3:
            by_aspect[asp].add(sent)

    labels_5 = {asp: aggregate_sentiments(by_aspect.get(asp, set())) for asp in ASPECTS}
    labels_4 = {asp: collapse_mixed_to_neutral(val) for asp, val in labels_5.items()}
    return labels_5, labels_4


def build_segment_records(
    reviews: list[dict[str, Any]],
    clean_meta_by_key: dict[tuple[str, str], dict[str, Any]],
    drop_statuses: set[str],
    drop_needs_adjudication: bool = False,
    drop_bilingual_unlabeled: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    stats = Counter()

    for rev in reviews:
        status = rev.get("status", "")
        if status in drop_statuses:
            stats[f"dropped_reviews_status_{status}"] += 1
            continue
        if drop_needs_adjudication and rev.get("needs_adjudication"):
            stats["dropped_reviews_needs_adjudication"] += 1
            continue

        stats["kept_reviews"] += 1
        key = (str(rev["game_id"]), str(rev["review_id"]))
        meta = clean_meta_by_key.get(key, {})
        is_checkbox = bool(
            meta.get("is_checkbox_template")
            if "is_checkbox_template" in meta
            else len(CHECKBOX_RE.findall(rev.get("review_text", ""))) >= 3
        )
        dup_group_id = meta.get("dup_group_id") or compute_dup_group_id(rev.get("text_clean", ""))

        segments = rev.get("segments", [])
        bilingual_drop = detect_bilingual_unlabeled_segment_ids(rev) if drop_bilingual_unlabeled else set()

        seg_aspect_sents: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for op in rev.get("opinions", []):
            asp = op.get("aspect")
            sent = op.get("sentiment")
            if asp not in ASPECTS or sent not in SENTIMENTS_3:
                continue
            for sid in op.get("segment_ids", []):
                seg_aspect_sents[int(sid)][asp].add(sent)

        kept_segs = [s for s in segments if int(s["segment_id"]) not in bilingual_drop]
        stats["dropped_bilingual_unlabeled_segments"] += len(segments) - len(kept_segs)

        for idx, seg in enumerate(kept_segs):
            sid = int(seg["segment_id"])
            prev_text = kept_segs[idx - 1]["text"] if idx > 0 else ""
            curr_text = seg["text"]
            next_text = kept_segs[idx + 1]["text"] if idx + 1 < len(kept_segs) else ""

            context_parts = []
            if prev_text:
                context_parts.append(f"[PREV] {prev_text}")
            context_parts.append(f"[CURR] {curr_text}")
            if next_text:
                context_parts.append(f"[NEXT] {next_text}")
            context_text = " ".join(context_parts)

            asp_map = seg_aspect_sents.get(sid, {})
            labels_5 = {asp: aggregate_sentiments(asp_map.get(asp, set())) for asp in ASPECTS}
            labels_4 = {asp: collapse_mixed_to_neutral(val) for asp, val in labels_5.items()}
            active = {asp: val for asp, val in labels_5.items() if val != "none"}

            if any(v == "mixed" for v in labels_5.values()):
                stats["segments_with_same_aspect_mixed"] += 1
            if active:
                stats["labeled_segments"] += 1
            else:
                stats["unlabeled_segments"] += 1

            records.append(
                {
                    "id": f"{rev['game_id']}_{rev['review_id']}_s{sid}",
                    "game_id": str(rev["game_id"]),
                    "game_name": rev["game_name"],
                    "review_id": str(rev["review_id"]),
                    "split": rev["split"],
                    "segment_id": sid,
                    "start": seg["start"],
                    "end": seg["end"],
                    "prev_text": prev_text,
                    "text": curr_text,
                    "next_text": next_text,
                    "context_text": context_text,
                    "review_status": status,
                    "needs_adjudication": bool(rev.get("needs_adjudication", False)),
                    "human_verified": bool(rev.get("human_verified", False)),
                    "is_checkbox_template": is_checkbox,
                    "dup_group_id": dup_group_id,
                    "aspect_labels_5class": labels_5,
                    "aspect_labels_4class": labels_4,
                    "active_aspects": active,
                }
            )

    stats["total_output_segments"] = len(records)
    return records, dict(stats)


def build_review_and_sft_records(
    reviews: list[dict[str, Any]],
    clean_meta_by_key: dict[tuple[str, str], dict[str, Any]],
    drop_statuses: set[str],
    drop_needs_adjudication: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    review_records: list[dict[str, Any]] = []
    sft_records: list[dict[str, Any]] = []
    stats = Counter()

    for rev in reviews:
        status = rev.get("status", "")
        if status in drop_statuses:
            stats[f"dropped_status_{status}"] += 1
            continue
        if drop_needs_adjudication and rev.get("needs_adjudication"):
            stats["dropped_needs_adjudication"] += 1
            continue

        key = (str(rev["game_id"]), str(rev["review_id"]))
        meta = clean_meta_by_key.get(key, {})
        dup_group_id = meta.get("dup_group_id") or compute_dup_group_id(rev.get("text_clean", ""))
        is_checkbox = bool(
            meta.get("is_checkbox_template")
            if "is_checkbox_template" in meta
            else len(CHECKBOX_RE.findall(rev.get("review_text", ""))) >= 3
        )
        labels_5, labels_4 = review_aspect_map(rev)
        active_5 = {asp: val for asp, val in labels_5.items() if val != "none"}
        active_4 = {asp: val for asp, val in labels_4.items() if val != "none"}

        review_records.append(
            {
                "id": f"{rev['game_id']}_{rev['review_id']}",
                "game_id": str(rev["game_id"]),
                "game_name": rev["game_name"],
                "review_id": str(rev["review_id"]),
                "split": rev["split"],
                "sampling_bucket": rev.get("sampling_bucket"),
                "source_streams": rev.get("source_streams", []),
                "voted_up": rev.get("voted_up"),
                "text_clean": rev["text_clean"],
                "word_count": len(rev["text_clean"].split()),
                "status": status,
                "needs_adjudication": bool(rev.get("needs_adjudication", False)),
                "human_verified": bool(rev.get("human_verified", False)),
                "is_checkbox_template": is_checkbox,
                "dup_group_id": dup_group_id,
                "aspect_labels_5class": labels_5,
                "aspect_labels_4class": labels_4,
                "active_aspects_5class": active_5,
                "active_aspects_4class": active_4,
                "opinions": rev.get("opinions", []),
            }
        )

        assistant_payload = {
            "status": status,
            "aspects": active_5,
        }
        sft_records.append(
            {
                "id": f"{rev['game_id']}_{rev['review_id']}",
                "split": rev["split"],
                "game_name": rev["game_name"],
                "needs_adjudication": bool(rev.get("needs_adjudication", False)),
                "human_verified": bool(rev.get("human_verified", False)),
                "messages": [
                    {"role": "system", "content": SFT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Game: {rev['game_name']}\nReview:\n{rev['text_clean']}",
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps(assistant_payload, ensure_ascii=False),
                    },
                ],
            }
        )
        stats["kept_reviews"] += 1

    return review_records, sft_records, dict(stats)


def compute_split_audit(
    name: str,
    reviews: list[dict[str, Any]],
    clean_meta_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    statuses = Counter()
    buckets = Counter()
    games = Counter()
    opinion_counts: dict[str, Counter[str]] = {asp: Counter() for asp in ASPECTS}
    review_aspect_5: dict[str, Counter[str]] = {asp: Counter() for asp in ASPECTS}
    review_aspect_agg = Counter()
    word_counts: list[int] = []
    needs_adj = 0
    human_verified = 0
    checkbox_count = 0
    bilingual_unlabeled_segs = 0
    total_segments = 0
    labeled_segments = 0
    same_aspect_conflict_segs = 0

    for rev in reviews:
        statuses[rev.get("status", "")] += 1
        buckets[rev.get("sampling_bucket") or "unknown"] += 1
        games[f"{rev['game_id']}:{rev['game_name']}"] += 1
        if rev.get("needs_adjudication"):
            needs_adj += 1
        if rev.get("human_verified"):
            human_verified += 1

        wc = len((rev.get("text_clean") or "").split())
        word_counts.append(wc)

        key = (str(rev["game_id"]), str(rev["review_id"]))
        meta = clean_meta_by_key.get(key, {})
        if meta.get("is_checkbox_template") or len(CHECKBOX_RE.findall(rev.get("review_text", ""))) >= 3:
            checkbox_count += 1

        bilingual_unlabeled_segs += len(detect_bilingual_unlabeled_segment_ids(rev))
        segs = rev.get("segments", [])
        total_segments += len(segs)

        seg_map: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for op in rev.get("opinions", []):
            asp = op.get("aspect")
            sent = op.get("sentiment")
            if asp in ASPECTS and sent in SENTIMENTS_3:
                opinion_counts[asp][sent] += 1
                for sid in op.get("segment_ids", []):
                    seg_map[int(sid)][asp].add(sent)

        labeled_segments += len(seg_map)
        for asp_sents in seg_map.values():
            if any("positive" in s and "negative" in s for s in asp_sents.values()):
                same_aspect_conflict_segs += 1

        labels_5, _ = review_aspect_map(rev)
        for asp, val in labels_5.items():
            if val != "none":
                review_aspect_5[asp][val] += 1
                review_aspect_agg[val] += 1

    return {
        "split_file": name,
        "total_reviews": len(reviews),
        "human_verified": human_verified,
        "needs_adjudication": needs_adj,
        "checkbox_templates": checkbox_count,
        "statuses": dict(statuses),
        "sampling_buckets": dict(buckets),
        "by_game": dict(sorted(games.items())),
        "word_length": {
            "median": percentile(word_counts, 0.50),
            "p90": percentile(word_counts, 0.90),
            "max": max(word_counts) if word_counts else 0,
            "gt_300_words": sum(1 for w in word_counts if w > 300),
            "gt_400_words": sum(1 for w in word_counts if w > 400),
            "le_5_words": sum(1 for w in word_counts if w <= 5),
        },
        "segments": {
            "total": total_segments,
            "labeled": labeled_segments,
            "unlabeled": total_segments - labeled_segments,
            "bilingual_unlabeled_detected": bilingual_unlabeled_segs,
            "same_aspect_mixed_segments": same_aspect_conflict_segs,
        },
        "review_aspect_aggregates": dict(review_aspect_agg),
        "opinion_aspect_sentiment": {
            asp: {s: opinion_counts[asp][s] for s in SENTIMENTS_3} for asp in ASPECTS
        },
        "review_aspect_sentiment_5class": {
            asp: {s: review_aspect_5[asp][s] for s in ["positive", "negative", "neutral", "mixed"]}
            for asp in ASPECTS
        },
    }


def compute_class_weights(
    records: list[dict[str, Any]],
    label_field: str,
    classes: list[str],
) -> dict[str, dict[str, float]]:
    weights: dict[str, dict[str, float]] = {}
    n = len(records)
    if n == 0:
        return weights
    for asp in ASPECTS:
        counts = Counter(r[label_field][asp] for r in records)
        present_classes = [c for c in classes if counts[c] > 0]
        k = max(1, len(present_classes))
        weights[asp] = {
            c: round(n / (k * counts[c]), 4) if counts[c] > 0 else 0.0 for c in classes
        }
    return weights


def stratified_sample_reviews(
    candidates: list[dict[str, Any]],
    target_n: int,
    rng: random.Random,
    min_negative: int = 0,
) -> list[dict[str, Any]]:
    """Sample unique-dup_group reviews stratified by (primary_stream, voted_up)."""
    by_dup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_dup[row["dup_group_id"]].append(row)

    deduped: list[dict[str, Any]] = []
    for dup_id in sorted(by_dup):
        group = sorted(by_dup[dup_id], key=lambda x: str(x["review_id"]))
        deduped.append(group[0])

    if len(deduped) <= target_n:
        rng.shuffle(deduped)
        return deduped

    def stratum_key(row: dict[str, Any]) -> tuple[str, bool]:
        streams = row.get("source_streams") or []
        stream = "recent" if "recent" in streams else "helpful_365d"
        return (stream, bool(row.get("voted_up")))

    strata: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in deduped:
        strata[stratum_key(row)].append(row)
    for key in strata:
        strata[key].sort(key=lambda x: str(x["review_id"]))
        rng.shuffle(strata[key])

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    if min_negative > 0:
        neg_pool = [r for r in deduped if not r.get("voted_up")]
        neg_pool.sort(key=lambda x: str(x["review_id"]))
        rng.shuffle(neg_pool)
        take_neg = min(min_negative, len(neg_pool), target_n)
        for r in neg_pool[:take_neg]:
            selected.append(r)
            selected_ids.add(str(r["review_id"]))

    remaining = target_n - len(selected)
    if remaining > 0:
        avail_by_stratum = {
            k: [r for r in rows if str(r["review_id"]) not in selected_ids]
            for k, rows in strata.items()
        }
        total_avail = sum(len(v) for v in avail_by_stratum.values())
        quotas: dict[tuple[str, bool], int] = {}
        remainders: list[tuple[float, tuple[str, bool]]] = []
        for k, rows in sorted(avail_by_stratum.items()):
            exact = remaining * len(rows) / max(1, total_avail)
            q = min(len(rows), int(math.floor(exact)))
            quotas[k] = q
            remainders.append((exact - q, k))

        allocated = sum(quotas.values())
        remainders.sort(key=lambda x: (-x[0], x[1]))
        for _, k in remainders:
            if allocated >= remaining:
                break
            if quotas[k] < len(avail_by_stratum[k]):
                quotas[k] += 1
                allocated += 1

        for k, q in sorted(quotas.items()):
            for r in avail_by_stratum[k][:q]:
                selected.append(r)
                selected_ids.add(str(r["review_id"]))

    rng.shuffle(selected)
    return selected[:target_n]


def to_annotation_template(
    row: dict[str, Any],
    segments_by_key: dict[tuple[str, str], list[dict[str, Any]]],
    sampling_bucket: str,
) -> dict[str, Any]:
    key = (str(row["game_id"]), str(row["review_id"]))
    segs = [
        {
            "segment_id": int(s["segment_id"]),
            "start": int(s["start"]),
            "end": int(s["end"]),
            "text": s["text"],
        }
        for s in sorted(segments_by_key.get(key, []), key=lambda x: int(x["segment_id"]))
    ]
    return {
        "game_id": str(row["game_id"]),
        "game_name": row["game_name"],
        "review_id": str(row["review_id"]),
        "split": row["split"],
        "sampling_bucket": sampling_bucket,
        "source_streams": row.get("source_streams", []),
        "voted_up": bool(row.get("voted_up")),
        "text_clean": row["text_clean"],
        "review_text": row["review_text"],
        "segments": segs,
        "status": "",
        "needs_adjudication": False,
        "notes": "",
        "opinions": [],
        "teacher_model": None,
        "annotation_source": "pending_gold",
        "human_verified": False,
        "guideline_version": "1.2",
        "batch_id": None,
    }


def sample_train_expansion_pool(
    clean_rows: list[dict[str, Any]],
    used_review_keys: set[tuple[str, str]],
    used_dup_ids: set[str],
    segments_by_key: dict[tuple[str, str], list[dict[str, Any]]],
    target_n: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample unused train reviews targeting neutral cues and positive rare aspects."""
    unused = [
        r
        for r in clean_rows
        if r.get("split") == "train"
        and (str(r["game_id"]), str(r["review_id"])) not in used_review_keys
        and r.get("dup_group_id") not in used_dup_ids
        and not r.get("is_checkbox_template")
        and int(r.get("clean_word_count") or 0) >= 10
    ]

    bucket_specs: list[tuple[str, int, Any]] = [
        (
            "expand_neutral_cues",
            int(target_n * 0.36),
            lambda r: bool(NEUTRAL_CUE_RE.search(r["text_clean"])),
        ),
        (
            "expand_pos_online_multiplayer",
            int(target_n * 0.18),
            lambda r: bool(r.get("voted_up"))
            and bool(RARE_ASPECT_KEYWORDS["online_multiplayer"].search(r["text_clean"])),
        ),
        (
            "expand_pos_external_services",
            int(target_n * 0.14),
            lambda r: bool(r.get("voted_up"))
            and bool(RARE_ASPECT_KEYWORDS["external_services"].search(r["text_clean"])),
        ),
        (
            "expand_pos_ui_ux",
            int(target_n * 0.16),
            lambda r: bool(r.get("voted_up"))
            and bool(RARE_ASPECT_KEYWORDS["ui_ux"].search(r["text_clean"])),
        ),
        (
            "expand_pos_performance_bugs",
            int(target_n * 0.16),
            lambda r: bool(r.get("voted_up"))
            and bool(RARE_ASPECT_KEYWORDS["performance_bugs"].search(r["text_clean"])),
        ),
    ]

    chosen: list[dict[str, Any]] = []
    chosen_keys: set[tuple[str, str]] = set()
    chosen_dups: set[str] = set()
    bucket_counts: dict[str, int] = {}

    for bucket_name, quota, pred in bucket_specs:
        pool = [
            r
            for r in unused
            if pred(r)
            and (str(r["game_id"]), str(r["review_id"])) not in chosen_keys
            and r.get("dup_group_id") not in chosen_dups
        ]
        pool.sort(key=lambda x: str(x["review_id"]))
        rng.shuffle(pool)
        taken = 0
        for r in pool:
            if taken >= quota:
                break
            key = (str(r["game_id"]), str(r["review_id"]))
            dup = r.get("dup_group_id")
            if dup in chosen_dups:
                continue
            chosen.append(to_annotation_template(r, segments_by_key, bucket_name))
            chosen_keys.add(key)
            if dup:
                chosen_dups.add(dup)
            taken += 1
        bucket_counts[bucket_name] = taken

    return chosen, bucket_counts


def export_human_review_workbook(
    dev_reviews: list[dict[str, Any]],
    train_reviews: list[dict[str, Any]],
    xlsx_path: Path,
) -> bool:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
    except ImportError:
        return False

    wb = Workbook()
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    warn_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    err_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")

    # Sheet 1: README
    ws_readme = wb.active
    ws_readme.title = "README"
    readme_rows = [
        ["Steam ABSA Human Verification Workbook (dev_150 -> dev_gold + train adjudication)"],
        [""],
        ["1. Status codes:", "a = annotated (has >=1 aspect opinion) | nsa = no specific aspect | oos = out-of-scope only | na = unannotatable/ironic | wl = wrong language (exclude)"],
        ["2. Allowed aspects (9):", ", ".join(ASPECTS)],
        ["3. Allowed opinion sentiments (3):", "positive, negative, neutral (NOTE: mixed only occurs at review-aspect aggregation when both positive and negative opinions exist for the same aspect)."],
        ["4. Priority order on 'dev_reviews':", "Rows with needs_adjudication=TRUE, status=wl, status=na, status=oos appear at the top (highlighted)."],
        ["5. Completion:", "Fill 'verified_status', update 'verified_opinions_json' if changed, and set 'human_verified' to TRUE."],
    ]
    for r in readme_rows:
        ws_readme.append(r)
    ws_readme["A1"].font = Font(bold=True, size=13)
    ws_readme.column_dimensions["A"].width = 36
    ws_readme.column_dimensions["B"].width = 110

    def style_header(ws: Any, headers: list[str]) -> None:
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

    def priority_key(rev: dict[str, Any]) -> tuple[int, int, str]:
        st = rev.get("status", "")
        st_rank = {"wl": 0, "na": 1, "oos": 2, "nsa": 3, "a": 4}.get(st, 5)
        adj_rank = 0 if rev.get("needs_adjudication") else 1
        return (adj_rank, st_rank, str(rev.get("review_id", "")))

    def format_opinions_summary(rev: dict[str, Any]) -> str:
        ops = rev.get("opinions", [])
        if not ops:
            return "(none)"
        return "\n".join(
            f"[{op['aspect']} | {op['sentiment']}] (segs {op.get('segment_ids', [])}): {op.get('evidence_text', '')}"
            for op in ops
        )

    # Sheet 2: dev_reviews
    ws_dev = wb.create_sheet("dev_reviews")
    dev_headers = [
        "priority_flag", "game_name", "review_id", "voted_up", "status", "needs_adjudication",
        "text_clean", "opinions_summary", "teacher_notes", "verified_status",
        "verified_opinions_json", "human_verified", "reviewer_note",
    ]
    style_header(ws_dev, dev_headers)
    for rev in sorted(dev_reviews, key=priority_key):
        flag = "CHECK" if (rev.get("needs_adjudication") or rev.get("status") in {"wl", "na", "oos"}) else ""
        ws_dev.append([
            flag,
            rev["game_name"],
            str(rev["review_id"]),
            bool(rev.get("voted_up")),
            rev.get("status", ""),
            bool(rev.get("needs_adjudication", False)),
            rev.get("text_clean", ""),
            format_opinions_summary(rev),
            rev.get("notes", ""),
            rev.get("status", ""),
            json.dumps(rev.get("opinions", []), ensure_ascii=False),
            False,
            "",
        ])
        row_idx = ws_dev.max_row
        if rev.get("status") in {"wl", "na"}:
            for c in range(1, 7):
                ws_dev.cell(row=row_idx, column=c).fill = err_fill
        elif rev.get("needs_adjudication"):
            for c in range(1, 7):
                ws_dev.cell(row=row_idx, column=c).fill = warn_fill

    for col, w in [("A", 12), ("B", 22), ("C", 14), ("D", 10), ("E", 10), ("F", 16), ("G", 55), ("H", 55), ("I", 38), ("J", 14), ("K", 40), ("L", 14), ("M", 30)]:
        ws_dev.column_dimensions[col].width = w

    # Sheet 3: dev_opinions
    ws_ops = wb.create_sheet("dev_opinions")
    style_header(
        ws_ops,
        ["game_name", "review_id", "aspect", "sentiment", "segment_ids", "evidence_text", "verdict (ok/fix/drop)", "corrected_aspect", "corrected_sentiment"],
    )
    for rev in sorted(dev_reviews, key=priority_key):
        for op in rev.get("opinions", []):
            ws_ops.append([
                rev["game_name"],
                str(rev["review_id"]),
                op["aspect"],
                op["sentiment"],
                ",".join(str(x) for x in op.get("segment_ids", [])),
                op.get("evidence_text", ""),
                "ok",
                "",
                "",
            ])
    for col, w in [("A", 22), ("B", 14), ("C", 20), ("D", 12), ("E", 12), ("F", 65), ("G", 18), ("H", 20), ("I", 18)]:
        ws_ops.column_dimensions[col].width = w

    # Sheet 4: train_adjudication
    ws_tr = wb.create_sheet("train_adjudication")
    style_header(ws_tr, dev_headers)
    train_queue = [
        r for r in train_reviews if r.get("needs_adjudication") or r.get("status") in {"wl", "na"}
    ]
    for rev in sorted(train_queue, key=priority_key):
        ws_tr.append([
            "CHECK",
            rev["game_name"],
            str(rev["review_id"]),
            bool(rev.get("voted_up")),
            rev.get("status", ""),
            bool(rev.get("needs_adjudication", False)),
            rev.get("text_clean", ""),
            format_opinions_summary(rev),
            rev.get("notes", ""),
            rev.get("status", ""),
            json.dumps(rev.get("opinions", []), ensure_ascii=False),
            False,
            "",
        ])
    for col, w in [("A", 12), ("B", 22), ("C", 14), ("D", 10), ("E", 10), ("F", 16), ("G", 55), ("H", 55), ("I", 38), ("J", 14), ("K", 40), ("L", 14), ("M", 30)]:
        ws_tr.column_dimensions[col].width = w

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_path)
    return True


def build_audit_markdown(
    train_audit: dict[str, Any],
    dev_audit: dict[str, Any],
    leakage: dict[str, int],
    finetune_manifest: dict[str, Any],
    gold_manifest: dict[str, Any],
) -> str:
    def aspect_table(audit: dict[str, Any]) -> list[str]:
        lines = [
            "| Aspect | Op Pos | Op Neg | Op Neu | Rev Pos | Rev Neg | Rev Neu | Rev Mixed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for asp in ASPECTS:
            op = audit["opinion_aspect_sentiment"][asp]
            rv = audit["review_aspect_sentiment_5class"][asp]
            lines.append(
                f"| `{asp}` | {op['positive']} | {op['negative']} | {op['neutral']} | "
                f"{rv['positive']} | {rv['negative']} | {rv['neutral']} | {rv['mixed']} |"
            )
        return lines

    lines = [
        "# Steam ABSA 1k Labeled Audit & Fine-Tune Preparation Report",
        "",
        f"Generated: `{finetune_manifest['generated_at']}`",
        "",
        "## 1. Split Overview (`train_850` vs `dev_150`)",
        "",
        "| Metric | `train_850.jsonl` | `dev_150.jsonl` |",
        "|---|---:|---:|",
        f"| Total reviews | {train_audit['total_reviews']} | {dev_audit['total_reviews']} |",
        f"| Human verified | {train_audit['human_verified']} | {dev_audit['human_verified']} |",
        f"| Needs adjudication | {train_audit['needs_adjudication']} | {dev_audit['needs_adjudication']} |",
        f"| Checkbox templates | {train_audit['checkbox_templates']} | {dev_audit['checkbox_templates']} |",
        f"| Status `a` / `nsa` / `oos` / `na` / `wl` | "
        f"{train_audit['statuses'].get('a',0)} / {train_audit['statuses'].get('nsa',0)} / {train_audit['statuses'].get('oos',0)} / {train_audit['statuses'].get('na',0)} / {train_audit['statuses'].get('wl',0)} | "
        f"{dev_audit['statuses'].get('a',0)} / {dev_audit['statuses'].get('nsa',0)} / {dev_audit['statuses'].get('oos',0)} / {dev_audit['statuses'].get('na',0)} / {dev_audit['statuses'].get('wl',0)} |",
        f"| Median / P90 / Max words | {train_audit['word_length']['median']:.0f} / {train_audit['word_length']['p90']:.0f} / {train_audit['word_length']['max']} | {dev_audit['word_length']['median']:.0f} / {dev_audit['word_length']['p90']:.0f} / {dev_audit['word_length']['max']} |",
        f"| Reviews > 300 words | {train_audit['word_length']['gt_300_words']} | {dev_audit['word_length']['gt_300_words']} |",
        f"| Total / Labeled segments | {train_audit['segments']['total']} / {train_audit['segments']['labeled']} | {dev_audit['segments']['total']} / {dev_audit['segments']['labeled']} |",
        f"| Bilingual unlabeled segments filtered | {train_audit['segments']['bilingual_unlabeled_detected']} | {dev_audit['segments']['bilingual_unlabeled_detected']} |",
        f"| Same-aspect mixed segments | {train_audit['segments']['same_aspect_mixed_segments']} | {dev_audit['segments']['same_aspect_mixed_segments']} |",
        "",
        "## 2. Aspect × Sentiment Distribution — `train_850`",
        "",
        *aspect_table(train_audit),
        "",
        "## 3. Aspect × Sentiment Distribution — `dev_150`",
        "",
        *aspect_table(dev_audit),
        "",
        "## 4. Model-Ready Filtered Fine-Tune Outputs",
        f"- Review-level kept: `train` = **{finetune_manifest['review_level']['train_rows']}**, `dev` = **{finetune_manifest['review_level']['dev_rows']}** (dropped statuses: `{finetune_manifest['dropped_statuses']}`).",
        f"- Segment-level kept: `train` = **{finetune_manifest['segment_level']['train_rows']}**, `dev` = **{finetune_manifest['segment_level']['dev_rows']}**.",
        f"- Leakage checks: `{json.dumps(leakage)}`",
        "",
        "## 5. Missing Gold Benchmark & Expansion Pools Generated",
        f"- `test_gold_pool`: **{gold_manifest['test_gold_pool']['count']}** reviews across 7 in-domain games (strictly from `split == 'test'`).",
        f"- `unseen_test_gold_pool`: **{gold_manifest['unseen_test_gold_pool']['count']}** reviews from Hades (`split == 'unseen_test'`, negative reviews = **{gold_manifest['unseen_test_gold_pool']['negative_reviews']}**).",
        f"- `train_rare_expansion_pool`: **{gold_manifest['train_rare_expansion_pool']['count']}** unused `train` reviews targeting neutral cues and positive rare aspects.",
    ]
    return "\n".join(lines) + "\n"


def run_preparation(
    clean_dir: Path,
    labeled_dir: Path,
    audit_output_dir: Path,
    finetune_output_dir: Path,
    seed: int = 42,
    test_per_game: int = 30,
    unseen_target: int = 150,
    unseen_min_negative: int = 25,
    train_expand_target: int = 500,
    drop_needs_adjudication_train: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)

    clean_rows = read_jsonl(clean_dir / "reviews_clean.jsonl")
    clean_segments = read_jsonl(clean_dir / "reviews_segments.jsonl")
    train_labeled = read_jsonl(labeled_dir / "train_850.jsonl")
    dev_labeled = read_jsonl(labeled_dir / "dev_150.jsonl")

    clean_meta_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["game_id"]), str(r["review_id"])): r for r in clean_rows
    }
    segments_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for seg in clean_segments:
        segments_by_key[(str(seg["game_id"]), str(seg["review_id"]))].append(seg)

    # 1. Separate audits
    train_audit = compute_split_audit("train_850.jsonl", train_labeled, clean_meta_by_key)
    dev_audit = compute_split_audit("dev_150.jsonl", dev_labeled, clean_meta_by_key)

    train_keys = {(str(r["game_id"]), str(r["review_id"])) for r in train_labeled}
    dev_keys = {(str(r["game_id"]), str(r["review_id"])) for r in dev_labeled}
    train_dups = {
        clean_meta_by_key.get((str(r["game_id"]), str(r["review_id"])), {}).get("dup_group_id")
        or compute_dup_group_id(r["text_clean"])
        for r in train_labeled
    }
    dev_dups = {
        clean_meta_by_key.get((str(r["game_id"]), str(r["review_id"])), {}).get("dup_group_id")
        or compute_dup_group_id(r["text_clean"])
        for r in dev_labeled
    }

    # 2. Sample missing Gold benchmark pools (test + unseen_test) + rare-aspect train expansion pool
    test_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unseen_candidates: list[dict[str, Any]] = []
    for row in clean_rows:
        if row.get("is_checkbox_template"):
            continue
        sp = row.get("split")
        if sp == "test":
            test_by_game[str(row["game_id"])].append(row)
        elif sp == "unseen_test":
            unseen_candidates.append(row)

    test_gold_pool: list[dict[str, Any]] = []
    test_by_game_counts: dict[str, int] = {}
    for gid in sorted(test_by_game):
        sampled = stratified_sample_reviews(test_by_game[gid], test_per_game, rng)
        test_by_game_counts[gid] = len(sampled)
        for row in sampled:
            test_gold_pool.append(to_annotation_template(row, segments_by_key, "test_gold_natural"))

    unseen_sampled = stratified_sample_reviews(
        unseen_candidates, unseen_target, rng, min_negative=unseen_min_negative
    )
    unseen_gold_pool = [
        to_annotation_template(row, segments_by_key, "unseen_test_gold_stratified")
        for row in unseen_sampled
    ]

    used_keys = train_keys | dev_keys
    used_dups = train_dups | dev_dups
    train_expansion_pool, expand_bucket_counts = sample_train_expansion_pool(
        clean_rows=clean_rows,
        used_review_keys=used_keys,
        used_dup_ids=used_dups,
        segments_by_key=segments_by_key,
        target_n=train_expand_target,
        rng=rng,
    )

    test_keys = {(r["game_id"], r["review_id"]) for r in test_gold_pool}
    unseen_keys = {(r["game_id"], r["review_id"]) for r in unseen_gold_pool}
    expand_keys = {(r["game_id"], r["review_id"]) for r in train_expansion_pool}
    test_dups = {clean_meta_by_key[k]["dup_group_id"] for k in test_keys}

    leakage = {
        "train_dev_key_overlap": len(train_keys & dev_keys),
        "train_dev_dup_overlap": len(train_dups & dev_dups),
        "train_test_key_overlap": len((train_keys | expand_keys) & test_keys),
        "dev_test_key_overlap": len(dev_keys & test_keys),
        "train_test_dup_overlap": len(train_dups & test_dups),
        "dev_test_dup_overlap": len(dev_dups & test_dups),
        "train_expand_overlap": len(train_keys & expand_keys),
        "unseen_indomain_overlap": len(unseen_keys & (train_keys | dev_keys | test_keys | expand_keys)),
    }
    assert all(v == 0 for v in leakage.values()), f"Leakage detected: {leakage}"

    # 3. Build model-ready fine-tune datasets
    drop_statuses = {"wl", "na"}
    seg_train, seg_train_stats = build_segment_records(
        train_labeled,
        clean_meta_by_key,
        drop_statuses=drop_statuses,
        drop_needs_adjudication=drop_needs_adjudication_train,
    )
    seg_dev, seg_dev_stats = build_segment_records(
        dev_labeled,
        clean_meta_by_key,
        drop_statuses=drop_statuses,
        drop_needs_adjudication=False,
    )

    rev_train, sft_train, rev_train_stats = build_review_and_sft_records(
        train_labeled,
        clean_meta_by_key,
        drop_statuses=drop_statuses,
        drop_needs_adjudication=drop_needs_adjudication_train,
    )
    rev_dev, sft_dev, rev_dev_stats = build_review_and_sft_records(
        dev_labeled,
        clean_meta_by_key,
        drop_statuses=drop_statuses,
        drop_needs_adjudication=False,
    )

    finetune_output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(finetune_output_dir / "segment_train.jsonl", seg_train)
    write_jsonl(finetune_output_dir / "segment_dev.jsonl", seg_dev)
    write_jsonl(finetune_output_dir / "review_train.jsonl", rev_train)
    write_jsonl(finetune_output_dir / "review_dev.jsonl", rev_dev)
    write_jsonl(finetune_output_dir / "llm_sft_train.jsonl", sft_train)
    write_jsonl(finetune_output_dir / "llm_sft_dev.jsonl", sft_dev)

    finetune_manifest = {
        "generated_at": utc_now_iso(),
        "seed": seed,
        "source_labeled_dir": str(labeled_dir),
        "dropped_statuses": sorted(drop_statuses),
        "drop_needs_adjudication_train": drop_needs_adjudication_train,
        "aspects": ASPECTS,
        "label_maps": {
            "4class": {lbl: idx for idx, lbl in enumerate(LABELS_4)},
            "5class": {lbl: idx for idx, lbl in enumerate(LABELS_5)},
        },
        "segment_level": {
            "train_rows": len(seg_train),
            "dev_rows": len(seg_dev),
            "train_stats": seg_train_stats,
            "dev_stats": seg_dev_stats,
            "train_class_weights_4class": compute_class_weights(seg_train, "aspect_labels_4class", LABELS_4),
        },
        "review_level": {
            "train_rows": len(rev_train),
            "dev_rows": len(rev_dev),
            "train_stats": rev_train_stats,
            "dev_stats": rev_dev_stats,
            "train_class_weights_4class": compute_class_weights(rev_train, "aspect_labels_4class", LABELS_4),
            "train_class_weights_5class": compute_class_weights(rev_train, "aspect_labels_5class", LABELS_5),
        },
        "llm_sft": {
            "train_rows": len(sft_train),
            "dev_rows": len(sft_dev),
        },
        "leakage_checks": leakage,
    }
    write_json(finetune_output_dir / "finetune_manifest.json", finetune_manifest)

    # 4. Write human review queues + workbook + gold pools + audit reports
    human_dir = audit_output_dir / "human_review"
    gold_dir = audit_output_dir / "gold_pools"

    dev_adj_queue = [
        r for r in dev_labeled if r.get("needs_adjudication") or r.get("status") in {"wl", "na", "oos"}
    ]
    train_adj_queue = [
        r for r in train_labeled if r.get("needs_adjudication") or r.get("status") in {"wl", "na"}
    ]
    write_jsonl(human_dir / "dev_150_priority_queue.jsonl", dev_adj_queue)
    write_jsonl(human_dir / "train_850_adjudication_queue.jsonl", train_adj_queue)
    xlsx_created = export_human_review_workbook(
        dev_labeled, train_labeled, human_dir / "dev_150_human_review.xlsx"
    )

    write_jsonl(gold_dir / f"test_gold_pool_{len(test_gold_pool)}.jsonl", test_gold_pool)
    write_jsonl(gold_dir / f"unseen_test_gold_pool_{len(unseen_gold_pool)}.jsonl", unseen_gold_pool)
    write_jsonl(
        gold_dir / f"train_rare_expansion_pool_{len(train_expansion_pool)}.jsonl",
        train_expansion_pool,
    )

    gold_manifest = {
        "generated_at": utc_now_iso(),
        "seed": seed,
        "test_gold_pool": {
            "filename": f"test_gold_pool_{len(test_gold_pool)}.jsonl",
            "count": len(test_gold_pool),
            "by_game": test_by_game_counts,
            "voted_up_count": sum(1 for r in test_gold_pool if r["voted_up"]),
        },
        "unseen_test_gold_pool": {
            "filename": f"unseen_test_gold_pool_{len(unseen_gold_pool)}.jsonl",
            "count": len(unseen_gold_pool),
            "voted_up_count": sum(1 for r in unseen_gold_pool if r["voted_up"]),
            "negative_reviews": sum(1 for r in unseen_gold_pool if not r["voted_up"]),
        },
        "train_rare_expansion_pool": {
            "filename": f"train_rare_expansion_pool_{len(train_expansion_pool)}.jsonl",
            "count": len(train_expansion_pool),
            "buckets": expand_bucket_counts,
        },
        "human_review_xlsx_created": xlsx_created,
        "leakage_checks": leakage,
    }
    write_json(gold_dir / "gold_pool_manifest.json", gold_manifest)

    audit_report = {
        "generated_at": utc_now_iso(),
        "train_850": train_audit,
        "dev_150": dev_audit,
        "leakage_checks": leakage,
        "finetune_manifest_summary": {
            "segment_train": len(seg_train),
            "segment_dev": len(seg_dev),
            "review_train": len(rev_train),
            "review_dev": len(rev_dev),
            "dev_priority_queue": len(dev_adj_queue),
            "train_adjudication_queue": len(train_adj_queue),
            "human_review_xlsx_created": xlsx_created,
        },
    }
    write_json(audit_output_dir / "audit_report.json", audit_report)
    (audit_output_dir / "AUDIT_SUMMARY.md").write_text(
        build_audit_markdown(train_audit, dev_audit, leakage, finetune_manifest, gold_manifest),
        encoding="utf-8",
    )

    return {
        "audit_report": audit_report,
        "finetune_manifest": finetune_manifest,
        "gold_manifest": gold_manifest,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit 1k labeled ABSA data, create human-review & missing gold pools, and export model-ready fine-tune splits."
    )
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean/steam_absa_8games_v1"))
    parser.add_argument("--labeled-dir", type=Path, default=Path("data/labeled/steam_absa_1k_v1"))
    parser.add_argument("--audit-output-dir", type=Path, default=Path("outputs/finetune_prep_1k_v1"))
    parser.add_argument("--finetune-output-dir", type=Path, default=Path("data/finetune/steam_absa_1k_v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-per-game", type=int, default=30)
    parser.add_argument("--unseen-target", type=int, default=150)
    parser.add_argument("--unseen-min-negative", type=int, default=25)
    parser.add_argument("--train-expand-target", type=int, default=500)
    parser.add_argument(
        "--drop-needs-adjudication-train",
        action="store_true",
        help="Exclude train reviews flagged with needs_adjudication=true from model-ready train exports.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_preparation(
        clean_dir=args.clean_dir,
        labeled_dir=args.labeled_dir,
        audit_output_dir=args.audit_output_dir,
        finetune_output_dir=args.finetune_output_dir,
        seed=args.seed,
        test_per_game=args.test_per_game,
        unseen_target=args.unseen_target,
        unseen_min_negative=args.unseen_min_negative,
        train_expand_target=args.train_expand_target,
        drop_needs_adjudication_train=args.drop_needs_adjudication_train,
    )
    fm = result["finetune_manifest"]
    gm = result["gold_manifest"]
    print(
        f"Preparation complete:\n"
        f"  - Model-ready segments: train={fm['segment_level']['train_rows']}, dev={fm['segment_level']['dev_rows']} -> {args.finetune_output_dir}\n"
        f"  - Model-ready reviews : train={fm['review_level']['train_rows']}, dev={fm['review_level']['dev_rows']} -> {args.finetune_output_dir}\n"
        f"  - Gold pools sampled  : test={gm['test_gold_pool']['count']}, unseen_test={gm['unseen_test_gold_pool']['count']}, train_expand={gm['train_rare_expansion_pool']['count']} -> {args.audit_output_dir / 'gold_pools'}\n"
        f"  - Audit & review pack : {args.audit_output_dir}"
    )


if __name__ == "__main__":
    main()
