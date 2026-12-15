import json


def load_by_id(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                data[str(row["review_id"])] = row
    return data


def to_set(opinions):
    return {(o["aspect"], o["sentiment"]) for o in (opinions or [])}


def sample_f1(gold_set, pred_set):
    if not gold_set and not pred_set:
        return 1.0
    if not gold_set or not pred_set:
        return 0.0
    tp = len(gold_set & pred_set)
    return 2 * tp / (len(gold_set) + len(pred_set))


def fmt(s):
    return sorted(list(s))


def main():
    gold = load_by_id("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/dev_150.jsonl")
    deb = load_by_id("outputs/preds/deberta_v3_base_test.jsonl")
    neo = load_by_id("outputs/preds/neobert_test_147.jsonl")
    qwen = load_by_id("outputs/preds/qwen3_4b_qlora_test.jsonl")

    neo_wins, qwen_wins, ties, exact_agree = 0, 0, 0, 0
    qwen_better_cases, neo_better_cases, both_fail_cases = [], [], []

    for rid, grow in gold.items():
        g = to_set(grow.get("opinions", []))
        d = to_set(deb.get(rid, {}).get("opinions", []))
        n = to_set(neo.get(rid, {}).get("opinions", []))
        q = to_set(qwen.get(rid, {}).get("opinions", []))

        fn, fq = sample_f1(g, n), sample_f1(g, q)
        if n == q:
            exact_agree += 1
        if fn > fq:
            neo_wins += 1
        elif fq > fn:
            qwen_wins += 1
        else:
            ties += 1

        text = grow.get("review_text", "").replace("\n", " ").strip()
        case = (abs(fq - fn), len(text), rid, text[:420], fmt(g), fmt(d), fmt(n), fmt(q), fn, fq)
        if fq > fn and len(text) <= 450:
            qwen_better_cases.append(case)
        elif fn > fq and len(text) <= 450:
            neo_better_cases.append(case)
        elif fn < 0.5 and fq < 0.5 and len(text) <= 450:
            both_fail_cases.append(case)

    print("=== Pairwise Comparison on Held-Out Test (N=147): NeoBERT vs Qwen3-4B QLoRA ===")
    print(f"Exact prediction agreement : {exact_agree}/{len(gold)} ({exact_agree/len(gold):.2%})")
    print(f"NeoBERT higher review F1   : {neo_wins}")
    print(f"Qwen3-4B higher review F1  : {qwen_wins}")
    print(f"Ties (equal review F1)     : {ties}")

    def show_cases(title, cases, limit=4):
        print(f"\n--- {title} ---")
        cases.sort(key=lambda x: (-x[0], x[1]))
        for _, _, rid, text, g, d, n, q, fn, fq in cases[:limit]:
            print(f"[ID={rid}] NeoF1={fn:.2f} | QwenF1={fq:.2f}")
            print(f"  Text   : {text}")
            print(f"  Gold   : {g}")
            print(f"  DeBERTa: {d}")
            print(f"  NeoBERT: {n}")
            print(f"  QLoRA  : {q}")

    show_cases("TOP CASES: Qwen3-4B QLoRA BEATS NeoBERT", qwen_better_cases)
    show_cases("TOP CASES: NeoBERT BEATS Qwen3-4B QLoRA", neo_better_cases)
    show_cases("TOP CASES: BOTH MODELS STRUGGLE (HARD EDGE CASES)", both_fail_cases)


if __name__ == "__main__":
    main()