from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path


def audit_train(path: Path) -> None:
    rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    ids = [str(r["review_id"]) for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate review_id found"

    text_map: dict[str, list[tuple[str, tuple[tuple[str, str], ...]]]] = defaultdict(list)
    missing_ev: list[str] = []
    checklists: list[str] = []
    flagged_noise: list[tuple[str, list[str], str]] = []
    word_counts: list[int] = []
    aspect_sent = Counter()

    for r in rows:
        rid = str(r["review_id"])
        text = r["review_text"]
        ops = r.get("opinions", [])
        sig = tuple(sorted((o["aspect"], o["sentiment"]) for o in ops))
        text_map[text.strip().lower()].append((rid, sig))

        words = text.split()
        word_counts.append(len(words))

        for o in ops:
            aspect_sent[(o["aspect"], o["sentiment"])] += 1
            if o.get("evidence", "") not in text:
                missing_ev.append(rid)

        if "☐" in text and "☑" in text:
            checklists.append(rid)

        flags: list[str] = []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) >= 20 and "☐" not in text:
            short_ratio = sum(1 for ln in lines if len(ln.split()) <= 2) / len(lines)
            if short_ratio >= 0.6:
                flags.append(f"spam_list({len(lines)})")

        alpha = [ch for ch in text if ch.isalpha()]
        non_ascii = sum(1 for ch in alpha if ord(ch) > 127)
        if len(alpha) >= 30 and (non_ascii / len(alpha)) >= 0.03:
            flags.append(f"non_ascii({non_ascii}/{len(alpha)})")
        if "translation:" in text.lower() or "\n---\n" in text:
            flags.append("possible_bilingual")

        if flags:
            preview = text[:120].replace("\n", " ")
            flagged_noise.append((rid, flags, preview))

    dup_texts = {k: v for k, v in text_map.items() if len(v) > 1}
    conflict_dups = {k: v for k, v in dup_texts.items() if len({sig for _, sig in v}) > 1}
    over_380w = sum(1 for w in word_counts if w > 380)

    print(f"Total train rows         : {len(rows)}")
    print(f"Empty-opinion rows       : {sum(1 for r in rows if not r.get('opinions'))}")
    print(f"Evidence not substring   : {len(missing_ev)}")
    print(f"Duplicate exact texts    : {len(dup_texts)} groups (label conflicts: {len(conflict_dups)})")
    for txt, items in dup_texts.items():
        print(f"  - {txt[:50]!r}: {[rid for rid, _ in items]}")
    print(f"Checklist reviews (☐/☑)  : {len(checklists)}")
    print(f"Approx >512 tokens (>380w): {over_380w} ({over_380w / len(rows) * 100:.1f}%)")
    print(f"Flagged bilingual/spam   : {len(flagged_noise)}")
    for rid, flags, preview in flagged_noise:
        print(f"  - {rid} [{', '.join(flags)}]: {preview}")


if __name__ == "__main__":
    audit_train(Path("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/train_850.jsonl"))