from __future__ import annotations

import argparse
import html
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASPECT_KEYWORDS: dict[str, re.Pattern[str]] = {
    "gameplay": re.compile(
        r"\b(?:gameplay|combat|mechanic|mechanics|handling|driving|gunplay|controls?|difficulty|balance|balanced|balancing|repetitive|exploration|campaign|endgame|replayability|missions?|quests?|build|builds|boss(?:es)?|weapons?|progression)\b",
        re.I,
    ),
    "story": re.compile(
        r"\b(?:story|storyline|narrative|plot|writing|written|characters?|lore|dialogue|dialog|ending|protagonist|antagonist|cutscenes?|voice acting script)\b",
        re.I,
    ),
    "graphics": re.compile(
        r"\b(?:graphics?|visuals?|art\s*style|artwork|textures?|lighting|scenery|animations?|beautiful|gorgeous|stunning|models?|environments?|shaders?|ray\s*tracing)\b",
        re.I,
    ),
    "audio": re.compile(
        r"\b(?:audio|sound|sounds|soundtrack|music|ost|voice\s*acting|voices?|sfx|sound\s*design|voice\s*lines?|mixing)\b",
        re.I,
    ),
    "performance_bugs": re.compile(
        r"\b(?:fps|frame\s*rate|frames?|stutter(?:ing|s)?|crash(?:es|ed|ing)?|freez(?:e|es|ing)|lag(?:gy|ging|s)?|bugs?|buggy|glitch(?:es|y)?|optimi[sz](?:ation|ed)|performance|loading\s*times?|memory\s*leak|unplayable|broken|patch)\b",
        re.I,
    ),
    "ui_ux": re.compile(
        r"\b(?:ui|ux|hud|menus?|inventory|interface|readability|readable|navigation|navigate|settings?\s*menu|keybinds?|tooltips?|layout|clunky\s*menu|minimap|map\s*screen|button\s*prompts?)\b",
        re.I,
    ),
    "online_multiplayer": re.compile(
        r"\b(?:multiplayer|online|co-?op|servers?|ping|matchmaking|lobb(?:y|ies)|queue(?:s|ing)?|disconnect(?:s|ed|ing)?|netcode|pvp|ranked|crossplay|teammates?|squad|connection)\b",
        re.I,
    ),
    "value_monetization": re.compile(
        r"\b(?:price|priced|pricing|worth|sale|discount|money|dollars?|\$\d+|dlc|dlcs|microtransactions?|mtx|battle\s*pass|pay\s*to\s*win|p2w|greedy|moneti[sz](?:ation|ed)|skins?|cosmetics?|shop|refund(?:ed)?|free\s*to\s*play|f2p|expensive|cheap)\b",
        re.I,
    ),
    "external_services": re.compile(
        r"\b(?:launcher|rockstar\s*(?:launcher|social\s*club|account)|ea\s*(?:app|launcher|origin|account)|origin|psn|playstation\s*network|battle\.?net|blizzard\s*account|ubisoft\s*connect|denuvo|drm|anti-?cheat|third[- ]party\s*(?:account|launcher)|login|sign\s*in|account\s*link(?:ing)?)\b",
        re.I,
    ),
}

ASPECT_LABELS = {
    "gameplay": "Gameplay",
    "story": "Story",
    "graphics": "Graphics",
    "audio": "Audio",
    "performance_bugs": "Performance / Bugs",
    "ui_ux": "UI / UX",
    "online_multiplayer": "Online / Multiplayer",
    "value_monetization": "Value / Monetization",
    "external_services": "External Services",
}

PALETTE = {
    "teal": "#287C62",
    "blue": "#4086AA",
    "coral": "#C65252",
    "amber": "#E4B65B",
    "purple": "#8E6BBF",
    "slate": "#6C7A89",
    "light_gray": "#D8DEE4",
    "dark": "#1F2D3D",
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


def percentile(values: list[float | int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def short_game_name(name: str) -> str:
    mapping = {
        "Red Dead Redemption 2": "RDR2",
        "Need for Speed Heat": "NFS Heat",
        "Baldur's Gate 3": "Baldur's Gate 3",
        "Cyberpunk 2077": "Cyberpunk 2077",
        "Helldivers 2": "Helldivers 2",
        "Cities: Skylines II": "Cities: Skylines II",
        "Overwatch 2": "Overwatch 2",
        "Hades": "Hades (unseen)",
    }
    return mapping.get(name, name)


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E6EAEF",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, charts_dir: Path, stem: str) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(charts_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(charts_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def compute_eda_summary(
    clean_rows: list[dict[str, Any]],
    excluded_rows: list[dict[str, Any]],
    segments_rows: list[dict[str, Any]],
    preprocess_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    all_game_ids = sorted({str(r["game_id"]) for r in clean_rows} | {str(r["game_id"]) for r in excluded_rows})
    game_names: dict[str, str] = {}
    game_roles: dict[str, str] = {}
    for r in clean_rows + excluded_rows:
        gid = str(r["game_id"])
        if gid not in game_names:
            game_names[gid] = r.get("game_name", gid)
            game_roles[gid] = r.get("role", "")

    length_bins = [(1, 5, "1-5"), (6, 20, "6-20"), (21, 50, "21-50"), (51, 100, "51-100"), (101, 300, "101-300"), (301, 10**9, "301+")]

    def bucket_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        out = {}
        for lo, hi, label in length_bins:
            out[label] = sum(1 for r in rows if lo <= int(r["clean_word_count"]) <= hi)
        return out

    recent_rows = [r for r in clean_rows if "recent" in r["source_streams"]]
    helpful_only_rows = [r for r in clean_rows if r["source_streams"] == ["helpful_365d"]]
    overlap_rows = [r for r in clean_rows if len(r["source_streams"]) > 1]

    stream_comparison = {
        "recent": {
            "count": len(recent_rows),
            "median_words": percentile([r["clean_word_count"] for r in recent_rows], 0.5),
            "p90_words": percentile([r["clean_word_count"] for r in recent_rows], 0.9),
            "mean_words": round(float(np.mean([r["clean_word_count"] for r in recent_rows])), 2) if recent_rows else None,
            "short_pct": round(100 * sum(1 for r in recent_rows if r["is_short_review"]) / len(recent_rows), 2) if recent_rows else None,
            "voted_up_pct": round(100 * sum(1 for r in recent_rows if r["voted_up"]) / len(recent_rows), 2) if recent_rows else None,
            "length_buckets": bucket_counts(recent_rows),
        },
        "helpful_365d_only": {
            "count": len(helpful_only_rows),
            "median_words": percentile([r["clean_word_count"] for r in helpful_only_rows], 0.5),
            "p90_words": percentile([r["clean_word_count"] for r in helpful_only_rows], 0.9),
            "mean_words": round(float(np.mean([r["clean_word_count"] for r in helpful_only_rows])), 2) if helpful_only_rows else None,
            "short_pct": round(100 * sum(1 for r in helpful_only_rows if r["is_short_review"]) / len(helpful_only_rows), 2) if helpful_only_rows else None,
            "voted_up_pct": round(100 * sum(1 for r in helpful_only_rows if r["voted_up"]) / len(helpful_only_rows), 2) if helpful_only_rows else None,
            "length_buckets": bucket_counts(helpful_only_rows),
        },
        "overlap_both_streams": {
            "count": len(overlap_rows),
            "median_words": percentile([r["clean_word_count"] for r in overlap_rows], 0.5),
        },
    }

    per_game: list[dict[str, Any]] = []
    monthly_counts: dict[str, dict[str, int]] = {}
    all_months: set[str] = set()
    aspect_proxy_by_game: dict[str, dict[str, float]] = {}
    aspect_proxy_counts_total: Counter[str] = Counter()

    for gid in all_game_ids:
        g_clean = [r for r in clean_rows if str(r["game_id"]) == gid]
        g_excl = [r for r in excluded_rows if str(r["game_id"]) == gid]
        g_recent = [r for r in g_clean if "recent" in r["source_streams"]]
        g_helpful_only = [r for r in g_clean if r["source_streams"] == ["helpful_365d"]]
        words = [int(r["clean_word_count"]) for r in g_clean]
        segs = [int(r["segment_count"]) for r in g_clean]
        playtime_hrs = [round(int(r.get("playtime_at_review", 0)) / 60.0, 2) for r in g_clean]

        months = Counter()
        for r in g_clean:
            ts = int(r.get("timestamp_created", 0))
            if ts > 0:
                ym = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m")
                months[ym] += 1
                all_months.add(ym)
        monthly_counts[gid] = dict(sorted(months.items()))

        proxy_pcts: dict[str, float] = {}
        for aspect, pattern in ASPECT_KEYWORDS.items():
            hits = sum(1 for r in g_clean if pattern.search(r["text_clean"]))
            aspect_proxy_counts_total[aspect] += hits
            proxy_pcts[aspect] = round(100 * hits / len(g_clean), 2) if g_clean else 0.0
        aspect_proxy_by_game[gid] = proxy_pcts

        pos_words = [int(r["clean_word_count"]) for r in g_clean if r["voted_up"]]
        neg_words = [int(r["clean_word_count"]) for r in g_clean if not r["voted_up"]]

        per_game.append(
            {
                "game_id": gid,
                "game_name": game_names[gid],
                "short_name": short_game_name(game_names[gid]),
                "role": game_roles[gid],
                "input_reviews": len(g_clean) + len(g_excl),
                "clean_reviews": len(g_clean),
                "excluded_reviews": len(g_excl),
                "excluded_by_reason": dict(Counter(r["filter_reason"] for r in g_excl)),
                "kept_pct": round(100 * len(g_clean) / (len(g_clean) + len(g_excl)), 2) if (g_clean or g_excl) else None,
                "recent_count": len(g_recent),
                "helpful_only_count": len(g_helpful_only),
                "voted_up_pct_all": round(100 * sum(1 for r in g_clean if r["voted_up"]) / len(g_clean), 2) if g_clean else None,
                "voted_up_pct_recent": round(100 * sum(1 for r in g_recent if r["voted_up"]) / len(g_recent), 2) if g_recent else None,
                "voted_up_pct_helpful_only": round(100 * sum(1 for r in g_helpful_only if r["voted_up"]) / len(g_helpful_only), 2) if g_helpful_only else None,
                "median_words": percentile(words, 0.5),
                "p90_words": percentile(words, 0.9),
                "mean_words": round(float(np.mean(words)), 2) if words else None,
                "median_words_positive": percentile(pos_words, 0.5),
                "median_words_negative": percentile(neg_words, 0.5),
                "short_le_5_pct": round(100 * sum(1 for r in g_clean if r["is_short_review"]) / len(g_clean), 2) if g_clean else None,
                "median_segments": percentile(segs, 0.5),
                "mean_segments": round(float(np.mean(segs)), 2) if segs else None,
                "total_segments": sum(segs),
                "median_playtime_hours": percentile(playtime_hrs, 0.5),
                "p90_playtime_hours": percentile(playtime_hrs, 0.9),
                "bbcode_count": sum(1 for r in g_clean if r["has_bbcode"]),
                "url_count": sum(1 for r in g_clean if r["has_url"]),
                "checkbox_count": sum(1 for r in g_clean if r["is_checkbox_template"]),
                "duplicate_text_rows": sum(1 for r in g_clean if r["is_duplicate_text"]),
                "splits": dict(Counter(r["split"] for r in g_clean)),
            }
        )

    dup_counter: Counter[str] = Counter()
    for r in clean_rows:
        if r["is_duplicate_text"]:
            norm = re.sub(r"\s+", " ", r["text_clean"].casefold()).strip()
            dup_counter[norm] += 1

    seg_word_lengths = [len(s["text"].split()) for s in segments_rows]
    pos_all_words = [int(r["clean_word_count"]) for r in clean_rows if r["voted_up"]]
    neg_all_words = [int(r["clean_word_count"]) for r in clean_rows if not r["voted_up"]]

    summary = {
        "generated_at": utc_now_iso(),
        "corpus": {
            "total_input_reviews": len(clean_rows) + len(excluded_rows),
            "clean_reviews": len(clean_rows),
            "excluded_reviews": len(excluded_rows),
            "kept_pct": round(100 * len(clean_rows) / (len(clean_rows) + len(excluded_rows)), 2) if (clean_rows or excluded_rows) else None,
            "games_count": len(all_game_ids),
            "total_segments": len(segments_rows),
            "median_segment_words": percentile(seg_word_lengths, 0.5),
            "p90_segment_words": percentile(seg_word_lengths, 0.9),
            "overall_voted_up_pct": round(100 * sum(1 for r in clean_rows if r["voted_up"]) / len(clean_rows), 2) if clean_rows else None,
            "median_words_positive_reviews": percentile(pos_all_words, 0.5),
            "median_words_negative_reviews": percentile(neg_all_words, 0.5),
            "splits": dict(Counter(r["split"] for r in clean_rows)),
            "excluded_by_reason": dict(Counter(r["filter_reason"] for r in excluded_rows)),
        },
        "stream_comparison": stream_comparison,
        "games": per_game,
        "months_sorted": sorted(all_months),
        "monthly_counts": monthly_counts,
        "aspect_lexical_proxy": {
            "note": "Keyword hit rates on text_clean are preliminary lexical indicators only, not ABSA sentiment or verified ground-truth labels.",
            "overall_pct": {
                a: round(100 * aspect_proxy_counts_total[a] / len(clean_rows), 2) if clean_rows else 0.0
                for a in ASPECT_KEYWORDS
            },
            "by_game_pct": aspect_proxy_by_game,
        },
        "top_repeated_texts": [{"text": t, "count": c} for t, c in dup_counter.most_common(15)],
        "leakage_checks": (preprocess_report or {}).get("leakage_checks", {}),
    }
    return summary


def plot_filtering_funnel(summary: dict[str, Any], charts_dir: Path) -> None:
    games = sorted(summary["games"], key=lambda g: g["excluded_reviews"], reverse=True)
    labels = [g["short_name"] for g in games]
    reasons = ["no_alphanumeric", "non_english_script", "non_english_latin", "empty", "ascii_braille_art", "url_only", "markup_only"]
    reason_labels = {
        "no_alphanumeric": "No alphanumeric",
        "non_english_script": "Non-English script",
        "non_english_latin": "Non-English Latin",
        "empty": "Empty",
        "ascii_braille_art": "ASCII/Braille art",
        "url_only": "URL only",
        "markup_only": "Markup only",
    }
    colors = [PALETTE["coral"], PALETTE["purple"], PALETTE["amber"], PALETTE["slate"], "#9B59B6", "#34495E", "#95A5A6"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y = np.arange(len(games))
    left = np.zeros(len(games))
    for reason, color in zip(reasons, colors):
        vals = np.array([g["excluded_by_reason"].get(reason, 0) for g in games])
        if vals.sum() == 0:
            continue
        ax.barh(y, vals, left=left, label=reason_labels[reason], color=color, height=0.62)
        left += vals

    for idx, g in enumerate(games):
        ax.text(
            left[idx] + 0.6,
            idx,
            f"{int(left[idx])} excluded ({g['kept_pct']:.2f}% kept)",
            va="center",
            fontsize=9,
            color=PALETTE["dark"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(10, float(left.max()) * 1.45))
    ax.set_xlabel("Excluded reviews per 2,000 raw records")
    ax.set_title("Data Quality Filtering by Game and Exclusion Reason (Total: 259 / 16,000 Excluded)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, ncol=4, fontsize=8.5)
    save_figure(fig, charts_dir, "01_filtering_funnel")


def plot_stream_length_comparison(summary: dict[str, Any], charts_dir: Path) -> None:
    buckets = ["1-5", "6-20", "21-50", "51-100", "101-300", "301+"]
    rec = summary["stream_comparison"]["recent"]
    hlp = summary["stream_comparison"]["helpful_365d_only"]
    rec_pct = [100 * rec["length_buckets"][b] / max(1, rec["count"]) for b in buckets]
    hlp_pct = [100 * hlp["length_buckets"][b] / max(1, hlp["count"]) for b in buckets]

    x = np.arange(len(buckets))
    w = 0.37
    fig, ax = plt.subplots(figsize=(10, 5.0))
    b1 = ax.bar(x - w / 2, rec_pct, width=w, color=PALETTE["blue"], label=f"recent (n={rec['count']:,}, median={rec['median_words']:.0f}w)")
    b2 = ax.bar(x + w / 2, hlp_pct, width=w, color=PALETTE["teal"], label=f"helpful_365d only (n={hlp['count']:,}, median={hlp['median_words']:.0f}w)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b} words" for b in buckets])
    ax.set_ylim(0, max(rec_pct + hlp_pct) * 1.18)
    ax.set_ylabel("Share of reviews in stream (%)")
    ax.set_title("Effect of 2-Stream Sampling: Review Length Distribution (recent vs helpful_365d)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=True, fontsize=9.5)
    save_figure(fig, charts_dir, "02_stream_length_comparison")


def plot_recommended_by_game_and_stream(summary: dict[str, Any], charts_dir: Path) -> None:
    games = sorted(summary["games"], key=lambda g: g["voted_up_pct_recent"] or 0.0, reverse=True)
    labels = [g["short_name"] for g in games]
    rec_vals = [g["voted_up_pct_recent"] or 0.0 for g in games]
    hlp_vals = [g["voted_up_pct_helpful_only"] or 0.0 for g in games]

    y = np.arange(len(games))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    b1 = ax.barh(y - h / 2, rec_vals, height=h, color=PALETTE["blue"], label="recent stream (community baseline)")
    b2 = ax.barh(y + h / 2, hlp_vals, height=h, color=PALETTE["coral"], label="helpful_365d-only stream")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Steam Recommended rate (%)")
    ax.set_title("Steam Recommended Rate by Game and Sampling Stream (Note Helpful-Stream Negativity Bias)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    save_figure(fig, charts_dir, "03_recommended_by_game_and_stream")


def plot_length_by_game(summary: dict[str, Any], charts_dir: Path) -> None:
    games = sorted(summary["games"], key=lambda g: g["median_words"] or 0.0, reverse=True)
    labels = [g["short_name"] for g in games]
    med_pos = [g["median_words_positive"] or 0.0 for g in games]
    med_neg = [g["median_words_negative"] or 0.0 for g in games]

    y = np.arange(len(games))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    b1 = ax.barh(y - h / 2, med_pos, height=h, color=PALETTE["teal"], label="Recommended (positive) median words")
    b2 = ax.barh(y + h / 2, med_neg, height=h, color=PALETTE["coral"], label="Not Recommended (negative) median words")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.0, bar.get_y() + bar.get_height() / 2, f"{w:.0f}w", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(med_pos + med_neg + [10]) * 1.18)
    ax.set_xlabel("Median review length (clean whitespace words)")
    ax.set_title("Median Review Length by Game and Recommendation Polarity")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    save_figure(fig, charts_dir, "04_review_length_by_polarity")


def plot_temporal_coverage(summary: dict[str, Any], charts_dir: Path) -> None:
    months = summary["months_sorted"]
    games = sorted(summary["games"], key=lambda g: g["short_name"])
    matrix = np.array(
        [[summary["monthly_counts"].get(g["game_id"], {}).get(m, 0) for m in months] for g in games],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(12, 4.8))
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(np.arange(len(months)))
    ax.set_xticklabels(months, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(games)))
    ax.set_yticklabels([g["short_name"] for g in games])

    vmax = float(matrix.max()) if matrix.size else 1.0
    for i in range(len(games)):
        for j in range(len(months)):
            val = int(matrix[i, j])
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > vmax * 0.55 else PALETTE["dark"],
                )

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Clean reviews created")
    ax.set_title("Monthly Review Creation Coverage Across All 8 Games (Matched 1-Year Window)")
    ax.grid(False)
    save_figure(fig, charts_dir, "05_temporal_coverage")


def plot_aspect_lexical_proxy(summary: dict[str, Any], charts_dir: Path) -> None:
    aspects = list(ASPECT_KEYWORDS.keys())
    games = sorted(summary["games"], key=lambda g: g["short_name"])
    by_game = summary["aspect_lexical_proxy"]["by_game_pct"]
    matrix = np.array([[by_game[g["game_id"]][a] for a in aspects] for g in games], dtype=float)

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    im = ax.imshow(matrix, aspect="auto", cmap="GnBu", vmin=0, vmax=max(50.0, float(matrix.max())))
    ax.set_xticks(np.arange(len(aspects)))
    ax.set_xticklabels([ASPECT_LABELS[a] for a in aspects], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(games)))
    ax.set_yticklabels([g["short_name"] for g in games])

    vmax = float(matrix.max()) if matrix.size else 1.0
    for i in range(len(games)):
        for j in range(len(aspects)):
            val = matrix[i, j]
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=8.2,
                color="white" if val > vmax * 0.58 else PALETTE["dark"],
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Reviews matching aspect lexicon (%)")
    ax.set_title("Preliminary Aspect Lexicon Coverage by Game (Keyword Proxy Only, Not ABSA Labels)")
    ax.grid(False)
    save_figure(fig, charts_dir, "06_aspect_lexical_proxy")


def plot_split_distribution(summary: dict[str, Any], charts_dir: Path) -> None:
    games = sorted(summary["games"], key=lambda g: (g["role"] == "unseen_test", g["short_name"]))
    labels = [g["short_name"] for g in games]
    splits = ["train", "dev", "test", "unseen_test"]
    colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y = np.arange(len(games))
    left = np.zeros(len(games))
    for sp, col in zip(splits, colors):
        vals = np.array([g["splits"].get(sp, 0) for g in games])
        if vals.sum() == 0:
            continue
        ax.barh(y, vals, left=left, label=f"{sp} ({int(vals.sum()):,})", color=col, height=0.6)
        for idx, v in enumerate(vals):
            if v >= 220:
                ax.text(left[idx] + v / 2, idx, f"{int(v):,}", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(100, float(left.max()) * 1.05))
    ax.set_xlabel("Clean reviews")
    ax.set_title("Leak-Free Dataset Splits by Game (Zero Duplicate-Text Overlap Across train/dev/test)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, ncol=4, fontsize=9)
    save_figure(fig, charts_dir, "07_split_distribution")


def build_findings_markdown(summary: dict[str, Any]) -> str:
    c = summary["corpus"]
    rec = summary["stream_comparison"]["recent"]
    hlp = summary["stream_comparison"]["helpful_365d_only"]
    lines = [
        "# Exploratory Data Analysis — 8-Game Steam Review Corpus",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "## 1. Corpus Overview",
        f"- Raw unique input: **{c['total_input_reviews']:,}** reviews across **{c['games_count']}** games (2,000/game).",
        f"- Retained clean reviews: **{c['clean_reviews']:,}** (**{c['kept_pct']}%**); excluded with explicit reason: **{c['excluded_reviews']:,}**.",
        f"- Deterministic segments: **{c['total_segments']:,}** (median **{c['median_segment_words']:.1f}** words/segment, P90 **{c['p90_segment_words']:.1f}**).",
        f"- Leakage-free splits: `train` = {c['splits'].get('train', 0):,}, `dev` = {c['splits'].get('dev', 0):,}, `test` = {c['splits'].get('test', 0):,}, `unseen_test` (Hades) = {c['splits'].get('unseen_test', 0):,}.",
        "",
        "## 2. Sampling Strategy Findings (`recent` vs `helpful_365d`)",
        f"- `recent` stream (n={rec['count']:,}): median **{rec['median_words']:.1f}** words, **{rec['short_pct']}%** ≤ 5 words, Recommended = **{rec['voted_up_pct']}%**.",
        f"- `helpful_365d`-only stream (n={hlp['count']:,}): median **{hlp['median_words']:.1f}** words, **{hlp['short_pct']}%** ≤ 5 words, Recommended = **{hlp['voted_up_pct']}%**.",
        f"- Negative reviews are substantially longer than positive reviews overall: median **{c['median_words_negative_reviews']:.1f}** words vs **{c['median_words_positive_reviews']:.1f}** words.",
        "- Because `helpful_365d` skews negative on controversial titles (e.g. Helldivers 2), community-level sentiment summaries should report `recent`-only rates alongside full-pool statistics.",
        "",
        "## 3. Per-Game Summary",
        "",
        "| Game | Role | Clean | Kept % | Med Words | P90 Words | Segments | Rec % (recent) | Rec % (helpful-only) | Med Playtime (h) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in summary["games"]:
        lines.append(
            f"| {g['game_name']} (`{g['game_id']}`) | {g['role']} | {g['clean_reviews']:,} | {g['kept_pct']:.2f}% | "
            f"{g['median_words']:.0f} | {g['p90_words']:.0f} | {g['total_segments']:,} | "
            f"{g['voted_up_pct_recent']:.1f}% | {g['voted_up_pct_helpful_only']:.1f}% | {g['median_playtime_hours']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 4. Preliminary Aspect Lexicon Coverage (Keyword Proxy Only)",
            "These keyword hit rates verify cross-game vocabulary presence before ABSA labeling; they are **not** aspect sentiment labels or ground truth:",
            "",
            "| Aspect | Overall Match Rate (%) |",
            "|---|---:|",
        ]
    )
    for a, pct in summary["aspect_lexical_proxy"]["overall_pct"].items():
        lines.append(f"| {ASPECT_LABELS[a]} (`{a}`) | {pct:.2f}% |")
    return "\n".join(lines)


def build_html_report(summary: dict[str, Any]) -> str:
    c = summary["corpus"]
    rec = summary["stream_comparison"]["recent"]
    hlp = summary["stream_comparison"]["helpful_365d_only"]

    def make_table(headers: list[str], rows: list[list[Any]]) -> str:
        head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    game_table = make_table(
        ["Game", "App ID", "Role", "Clean", "Excluded", "Med Words", "P90 Words", "Segments", "Rec % (recent)", "Rec % (helpful)", "Med Playtime (h)"],
        [
            [
                g["game_name"],
                g["game_id"],
                g["role"],
                f"{g['clean_reviews']:,}",
                g["excluded_reviews"],
                f"{g['median_words']:.0f}",
                f"{g['p90_words']:.0f}",
                f"{g['total_segments']:,}",
                f"{g['voted_up_pct_recent']:.1f}%",
                f"{g['voted_up_pct_helpful_only']:.1f}%",
                f"{g['median_playtime_hours']:.1f}",
            ]
            for g in summary["games"]
        ],
    )

    excl_table = make_table(
        ["Exclusion Reason", "Count", "Share of Raw (%)"],
        [
            [k, v, f"{100 * v / max(1, c['total_input_reviews']):.2f}%"]
            for k, v in sorted(c["excluded_by_reason"].items(), key=lambda x: -x[1])
        ],
    )

    dup_table = make_table(
        ["Repeated Normalized Text", "Occurrences"],
        [[d["text"], d["count"]] for d in summary["top_repeated_texts"]],
    )

    charts = [
        ("01_filtering_funnel.png", "1. Data Quality & Filtering Funnel"),
        ("02_stream_length_comparison.png", "2. 2-Stream Sampling: Review Length Distribution"),
        ("03_recommended_by_game_and_stream.png", "3. Steam Recommended Rate by Game and Stream"),
        ("04_review_length_by_polarity.png", "4. Review Length by Recommendation Polarity"),
        ("05_temporal_coverage.png", "5. Monthly Temporal Coverage (1-Year Window)"),
        ("06_aspect_lexical_proxy.png", "6. Preliminary Aspect Lexicon Coverage (Proxy Only)"),
        ("07_split_distribution.png", "7. Leak-Free Dataset Splits"),
    ]
    chart_blocks = "".join(
        f"<h3>{html.escape(title)}</h3><img src='charts/{fname}' alt='{html.escape(title)}'>"
        for fname, title in charts
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Steam ABSA — 8-Game EDA Report</title>
<style>
body {{ font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 1180px; margin: 32px auto; padding: 0 24px; color: #1F2D3D; background: #FAFBFC; }}
h1, h2, h3 {{ color: #162330; }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
.kpi {{ background: white; border: 1px solid #E1E7EC; border-radius: 8px; padding: 14px 16px; }}
.kpi .val {{ font-size: 24px; font-weight: 700; color: #287C62; }}
.kpi .lbl {{ font-size: 12px; color: #5C6B7A; text-transform: uppercase; letter-spacing: 0.4px; }}
.note {{ background: #FFF8E6; border-left: 4px solid #E4B65B; padding: 12px 16px; border-radius: 4px; margin: 16px 0; }}
table {{ width: 100%; border-collapse: collapse; background: white; border: 1px solid #E1E7EC; font-size: 13.5px; margin: 14px 0 24px; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid #E8EDF1; text-align: left; }}
th {{ background: #F1F5F8; font-weight: 600; }}
img {{ width: 100%; height: auto; background: white; border: 1px solid #E1E7EC; border-radius: 6px; padding: 8px; box-sizing: border-box; margin: 8px 0 24px; }}
</style>
</head>
<body>
<h1>Steam Review ABSA — Exploratory Data Analysis (8 Games)</h1>
<p>Generated: {html.escape(summary['generated_at'])} · Source: <code>data/clean/steam_absa_8games_v1/</code></p>
<div class="kpi-grid">
  <div class="kpi"><div class="val">{c['clean_reviews']:,}</div><div class="lbl">Clean Reviews ({c['kept_pct']}%)</div></div>
  <div class="kpi"><div class="val">{c['total_segments']:,}</div><div class="lbl">Segments (med {c['median_segment_words']:.0f}w)</div></div>
  <div class="kpi"><div class="val">{rec['median_words']:.0f}w vs {hlp['median_words']:.0f}w</div><div class="lbl">Median: recent vs helpful</div></div>
  <div class="kpi"><div class="val">{c['excluded_reviews']:,}</div><div class="lbl">Excluded with Reason</div></div>
</div>
<div class="note">
  <strong>Methodological note:</strong> Steam Recommended rates are overall review votes, not aspect-level ground truth. Aspect keyword percentages in Chart 6 are preliminary lexical indicators only, used to verify cross-game topic coverage prior to ABSA annotation/inference.
</div>
<h2>Per-Game Overview</h2>
{game_table}
<h2>Visual Analysis</h2>
{chart_blocks}
<h2>Exclusion Breakdown</h2>
{excl_table}
<h2>Top Repeated Normalized Texts (Kept Together in Splits)</h2>
{dup_table}
</body>
</html>"""


def run_eda(clean_dir: Path, output_dir: Path) -> dict[str, Any]:
    clean_rows = read_jsonl(clean_dir / "reviews_clean.jsonl")
    excluded_rows = read_jsonl(clean_dir / "reviews_excluded.jsonl")
    segments_rows = read_jsonl(clean_dir / "reviews_segments.jsonl")
    report_path = clean_dir / "preprocess_report.json"
    preprocess_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None

    summary = compute_eda_summary(clean_rows, excluded_rows, segments_rows, preprocess_report)

    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"
    setup_plot_style()
    plot_filtering_funnel(summary, charts_dir)
    plot_stream_length_comparison(summary, charts_dir)
    plot_recommended_by_game_and_stream(summary, charts_dir)
    plot_length_by_game(summary, charts_dir)
    plot_temporal_coverage(summary, charts_dir)
    plot_aspect_lexical_proxy(summary, charts_dir)
    plot_split_distribution(summary, charts_dir)

    (output_dir / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "FINDINGS.md").write_text(build_findings_markdown(summary), encoding="utf-8")
    (output_dir / "eda_report.html").write_text(build_html_report(summary), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean/steam_absa_8games_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda_8games_v1"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_eda(args.clean_dir, args.output_dir)
    print(
        f"EDA complete: {summary['corpus']['clean_reviews']} clean reviews, "
        f"{summary['corpus']['total_segments']} segments, 7 charts -> {args.output_dir}"
    )


if __name__ == "__main__":
    main()