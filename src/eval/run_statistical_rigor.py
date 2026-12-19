import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

ASPECTS = [
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
]
SENTIMENTS = ["positive", "negative", "neutral"]
ALL_LABELS = [(a, s) for a in ASPECTS for s in SENTIMENTS]
POS_NEG_LABELS = [(a, s) for a in ASPECTS for s in ("positive", "negative")]
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(ALL_LABELS)}


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def to_set(opinions):
    return {
        (o["aspect"], o["sentiment"])
        for o in (opinions or [])
        if (o["aspect"], o["sentiment"]) in LABEL_TO_IDX
    }


def to_aspect_set(pair_set):
    return {a for a, _ in pair_set}


def align_sets(gold_rows, pred_path):
    pred_map = {str(r["review_id"]): to_set(r.get("opinions", [])) for r in load_jsonl(pred_path)}
    gold_sets = [to_set(r.get("opinions", [])) for r in gold_rows]
    pred_sets = [pred_map.get(str(r["review_id"]), set()) for r in gold_rows]
    return gold_sets, pred_sets


def compute_metrics(gold_sets, pred_sets):
    tp = fp = fn = 0
    asp_tp = asp_fp = asp_fn = 0
    exact = 0
    gold_empty = empty_ok = spurious_ops = 0
    gold_non_empty = non_empty_pred_empty = 0

    per_cls = {lbl: [0, 0, 0] for lbl in ALL_LABELS}

    for g, p in zip(gold_sets, pred_sets):
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)

        ga, pa = to_aspect_set(g), to_aspect_set(p)
        asp_tp += len(ga & pa)
        asp_fp += len(pa - ga)
        asp_fn += len(ga - pa)

        if g == p:
            exact += 1
        if len(g) == 0:
            gold_empty += 1
            if len(p) == 0:
                empty_ok += 1
            else:
                spurious_ops += len(p)
        else:
            gold_non_empty += 1
            if len(p) == 0:
                non_empty_pred_empty += 1

        for lbl in g & p:
            per_cls[lbl][0] += 1
        for lbl in p - g:
            per_cls[lbl][1] += 1
        for lbl in g - p:
            per_cls[lbl][2] += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    asp_f1 = 2 * asp_tp / (2 * asp_tp + asp_fp + asp_fn) if (2 * asp_tp + asp_fp + asp_fn) else 0.0

    def cls_f1(lbl):
        c_tp, c_fp, c_fn = per_cls[lbl]
        return 2 * c_tp / (2 * c_tp + c_fp + c_fn) if (2 * c_tp + c_fp + c_fn) else 0.0

    macro_12 = float(np.mean([cls_f1(l) for l in POS_NEG_LABELS]))
    macro_18 = float(np.mean([cls_f1(l) for l in ALL_LABELS]))

    return {
        "micro_f1": micro_f1,
        "precision": prec,
        "recall": rec,
        "macro_12": macro_12,
        "macro_18": macro_18,
        "aspect_f1": asp_f1,
        "exact_match": exact / len(gold_sets),
        "empty_acc": empty_ok / gold_empty if gold_empty else 0.0,
        "halluc_rate": 1.0 - (empty_ok / gold_empty) if gold_empty else 0.0,
        "spurious_ops": spurious_ops,
        "gold_empty": gold_empty,
        "empty_ok": empty_ok,
        "non_empty_supp": non_empty_pred_empty / gold_non_empty if gold_non_empty else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def bootstrap_ci(gold_sets, pred_sets, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(gold_sets)
    micro_scores, asp_scores, exact_scores, empty_scores = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        g_b = [gold_sets[i] for i in idx]
        p_b = [pred_sets[i] for i in idx]
        m = compute_metrics(g_b, p_b)
        micro_scores.append(m["micro_f1"])
        asp_scores.append(m["aspect_f1"])
        exact_scores.append(m["exact_match"])
        empty_scores.append(m["empty_acc"])

    def ci95(arr):
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "micro_f1_ci": ci95(micro_scores),
        "aspect_f1_ci": ci95(asp_scores),
        "exact_match_ci": ci95(exact_scores),
        "empty_acc_ci": ci95(empty_scores),
    }


def paired_bootstrap_test(gold_sets, pred_a, pred_b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(gold_sets)
    obs_a = compute_metrics(gold_sets, pred_a)["micro_f1"]
    obs_b = compute_metrics(gold_sets, pred_b)["micro_f1"]
    obs_diff = obs_a - obs_b

    # Precompute per-review TP, FP, FN for fast vectorized bootstrap
    a_tp = np.array([len(g & p) for g, p in zip(gold_sets, pred_a)], dtype=np.int32)
    a_fp = np.array([len(p - g) for g, p in zip(gold_sets, pred_a)], dtype=np.int32)
    a_fn = np.array([len(g - p) for g, p in zip(gold_sets, pred_a)], dtype=np.int32)

    b_tp = np.array([len(g & p) for g, p in zip(gold_sets, pred_b)], dtype=np.int32)
    b_fp = np.array([len(p - g) for g, p in zip(gold_sets, pred_b)], dtype=np.int32)
    b_fn = np.array([len(g - p) for g, p in zip(gold_sets, pred_b)], dtype=np.int32)

    idx = rng.integers(0, n, size=(n_boot, n))
    sa_tp, sa_fp, sa_fn = a_tp[idx].sum(axis=1), a_fp[idx].sum(axis=1), a_fn[idx].sum(axis=1)
    sb_tp, sb_fp, sb_fn = b_tp[idx].sum(axis=1), b_fp[idx].sum(axis=1), b_fn[idx].sum(axis=1)

    da = 2 * sa_tp + sa_fp + sa_fn
    db = 2 * sb_tp + sb_fp + sb_fn
    fa = np.where(da > 0, 2 * sa_tp / da, 0.0)
    fb = np.where(db > 0, 2 * sb_tp / db, 0.0)
    diffs = fa - fb

    # Centered two-sided bootstrap p-value & win rate
    centered = diffs - diffs.mean()
    p_two_sided = float(np.mean(np.abs(centered) >= abs(obs_diff)))
    win_rate = float(np.mean(diffs > 0))
    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    # Exact two-sided McNemar test on Exact Review Match
    n10 = sum(1 for g, pa, pb in zip(gold_sets, pred_a, pred_b) if (pa == g) and (pb != g))
    n01 = sum(1 for g, pa, pb in zip(gold_sets, pred_a, pred_b) if (pa != g) and (pb == g))
    m = n10 + n01
    if m == 0:
        mcnemar_p = 1.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m)
        mcnemar_p = min(1.0, 2.0 * tail)

    return {
        "obs_a": obs_a,
        "obs_b": obs_b,
        "diff": obs_diff,
        "diff_ci": (ci_lo, ci_hi),
        "p_two_sided": p_two_sided,
        "win_rate_a": win_rate,
        "mcnemar_n10": n10,
        "mcnemar_n01": n01,
        "mcnemar_p": mcnemar_p,
    }


def encode_multilabel(rows):
    Y = np.zeros((len(rows), len(ALL_LABELS)), dtype=np.int32)
    for i, r in enumerate(rows):
        for lbl in to_set(r.get("opinions", [])):
            Y[i, LABEL_TO_IDX[lbl]] = 1
    return Y


def decode_probs(probs, threshold):
    pred_sets = []
    for row in probs:
        s = {ALL_LABELS[j] for j, p in enumerate(row) if p >= threshold}
        pred_sets.append(s)
    return pred_sets


def run_tfidf_lr(train_rows, val_rows, test_rows):
    X_tr = [r["review_text"] for r in train_rows]
    X_va = [r["review_text"] for r in val_rows]
    X_te = [r["review_text"] for r in test_rows]
    Y_tr = encode_multilabel(train_rows)

    t0 = time.perf_counter()
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10000,
        min_df=2,
        sublinear_tf=True,
    )
    X_tr_vec = vec.fit_transform(X_tr)
    clf = OneVsRestClassifier(
        LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42)
    )
    clf.fit(X_tr_vec, Y_tr)
    train_sec = time.perf_counter() - t0

    val_probs = clf.predict_proba(vec.transform(X_va))
    gold_val = [to_set(r.get("opinions", [])) for r in val_rows]

    best_tau, best_f1 = 0.5, -1.0
    for tau in np.arange(0.10, 0.91, 0.02):
        f1 = compute_metrics(gold_val, decode_probs(val_probs, tau))["micro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_tau = round(float(tau), 2)

    t1 = time.perf_counter()
    test_probs = clf.predict_proba(vec.transform(X_te))
    test_sec = time.perf_counter() - t1

    val_preds = decode_probs(val_probs, best_tau)
    test_preds = decode_probs(test_probs, best_tau)

    save_jsonl(
        [
            {
                "review_id": r["review_id"],
                "opinions": [{"aspect": a, "sentiment": s} for a, s in sorted(ps)],
            }
            for r, ps in zip(val_rows, val_preds)
        ],
        "outputs/preds/tfidf_lr_val.jsonl",
    )
    save_jsonl(
        [
            {
                "review_id": r["review_id"],
                "opinions": [{"aspect": a, "sentiment": s} for a, s in sorted(ps)],
            }
            for r, ps in zip(test_rows, test_preds)
        ],
        "outputs/preds/tfidf_lr_test.jsonl",
    )

    return {
        "best_tau": best_tau,
        "train_sec": train_sec,
        "test_sec": test_sec,
        "test_latency_ms": test_sec * 1000.0 / len(test_rows),
        "val_preds": val_preds,
        "test_preds": test_preds,
    }


def run_trivial_floors(train_rows, gold_sets, seed=42):
    Y_tr = encode_multilabel(train_rows)
    priors = Y_tr.mean(axis=0)
    top_idx = int(np.argmax(priors))
    top_label = ALL_LABELS[top_idx]

    # Majority single-label floor: predict most frequent (aspect, sentiment) on every review
    maj_preds = [{top_label} for _ in gold_sets]
    maj_m = compute_metrics(gold_sets, maj_preds)

    # Empirical-prior random floor averaged over 100 seeds
    rng = np.random.default_rng(seed)
    rand_f1s, rand_m12s, rand_em = [], [], []
    for _ in range(100):
        draw = rng.random((len(gold_sets), len(ALL_LABELS))) < priors
        r_preds = [{ALL_LABELS[j] for j in np.where(row)[0]} for row in draw]
        rm = compute_metrics(gold_sets, r_preds)
        rand_f1s.append(rm["micro_f1"])
        rand_m12s.append(rm["macro_12"])
        rand_em.append(rm["exact_match"])

    return {
        "top_label": top_label,
        "top_prior": float(priors[top_idx]),
        "majority_metrics": maj_m,
        "random_prior_micro_f1": float(np.mean(rand_f1s)),
        "random_prior_macro_12": float(np.mean(rand_m12s)),
        "random_prior_exact": float(np.mean(rand_em)),
    }


def print_env_info():
    print("================ 1. ENVIRONMENT & REPRODUCIBILITY ================")
    print(f"Python       : {platform.python_version()} ({platform.platform()})")
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "sklearn", "numpy"):
        try:
            mod = __import__(pkg)
            print(f"{pkg:<13}: {getattr(mod, '__version__', 'installed')}")
        except ImportError:
            print(f"{pkg:<13}: NOT INSTALLED")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"CUDA / GPU   : CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)}")
    except Exception:
        pass


def main():
    print_env_info()

    train_rows = load_jsonl("data/labeled/steam_absa_1k_v1/splits/train.jsonl")
    val_rows = load_jsonl("data/labeled/steam_absa_1k_v1/splits/val.jsonl")
    test_rows = load_jsonl("data/labeled/steam_absa_1k_v1/formatted_6aspects_final/dev_150.jsonl")

    gold_val = [to_set(r.get("opinions", [])) for r in val_rows]
    gold_test = [to_set(r.get("opinions", [])) for r in test_rows]

    print("\n================ 2. FLOOR BASELINES (TRAIN=708 -> VAL=128 / TEST=147) ================")
    tfidf = run_tfidf_lr(train_rows, val_rows, test_rows)
    print(
        f"TF-IDF + LogReg | best_tau={tfidf['best_tau']:.2f} | "
        f"train={tfidf['train_sec']:.2f}s | test_latency={tfidf['test_latency_ms']:.3f} ms/rev"
    )
    for split_name, g_sets in [("Val-128", gold_val), ("Test-147", gold_test)]:
        fl = run_trivial_floors(train_rows, g_sets)
        print(
            f"[{split_name}] Random (Empirical Prior, 100-run avg): "
            f"Micro-F1={fl['random_prior_micro_f1']:.4f} | Macro-12={fl['random_prior_macro_12']:.4f} | "
            f"Exact={fl['random_prior_exact']:.2%}"
        )
        mm = fl["majority_metrics"]
        print(
            f"[{split_name}] Majority-Label {fl['top_label']} (train freq={fl['top_prior']:.1%}): "
            f"Micro-F1={mm['micro_f1']:.4f} (P={mm['precision']:.4f}, R={mm['recall']:.4f}) | "
            f"Macro-12={mm['macro_12']:.4f} | Exact={mm['exact_match']:.2%}"
        )

    val_models = {
        "TF-IDF + LogReg": tfidf["val_preds"],
        "DeBERTa-v3-base": align_sets(val_rows, "outputs/preds/deberta_v3_base_val.jsonl")[1],
        "NeoBERT": align_sets(val_rows, "outputs/preds/neobert_val.jsonl")[1],
        "Qwen3-4B Few-shot": align_sets(val_rows, "outputs/preds/qwen3_4b_fewshot_val.jsonl")[1],
        "Qwen3-4B QLoRA": align_sets(val_rows, "outputs/preds/qwen3_4b_qlora_val.jsonl")[1],
    }

    test_models = {
        "TF-IDF + LogReg": tfidf["test_preds"],
        "DeBERTa-v3-base": align_sets(test_rows, "outputs/preds/deberta_v3_base_test.jsonl")[1],
        "NeoBERT": align_sets(test_rows, "outputs/preds/neobert_test_147.jsonl")[1],
        "Qwen3-4B QLoRA": align_sets(test_rows, "outputs/preds/qwen3_4b_qlora_test.jsonl")[1],
    }

    print("\n================ 3. METRICS + 95% BOOTSTRAP CI (B=1,000) ================")
    for split_name, g_sets, m_dict in [("VAL (N=128)", gold_val, val_models), ("TEST (N=147)", gold_test, test_models)]:
        print(f"\n--- {split_name} ---")
        for name, p_sets in m_dict.items():
            m = compute_metrics(g_sets, p_sets)
            ci = bootstrap_ci(g_sets, p_sets, n_boot=1000, seed=42)
            lo, hi = ci["micro_f1_ci"]
            elo, ehi = ci["exact_match_ci"]
            print(
                f"{name:<19} | Micro-F1={m['micro_f1']:.4f} [{lo:.4f}, {hi:.4f}] | "
                f"P={m['precision']:.4f} R={m['recall']:.4f} | "
                f"Macro12={m['macro_12']:.4f} Macro18={m['macro_18']:.4f} | "
                f"AspF1={m['aspect_f1']:.4f} | Exact={m['exact_match']:.2%} [{elo:.2%}, {ehi:.2%}] | "
                f"EmptyAcc={m['empty_acc']:.2%} ({m['empty_ok']}/{m['gold_empty']}, +{m['spurious_ops']} spur.) | "
                f"Supp={m['non_empty_supp']:.2%}"
            )

    print("\n================ 4. PAIRED SIGNIFICANCE TESTS (B=10,000 BOOTSTRAP + MCNEMAR) ================")
    pairs_test = [
        ("Qwen3-4B QLoRA", "NeoBERT"),
        ("Qwen3-4B QLoRA", "DeBERTa-v3-base"),
        ("NeoBERT", "DeBERTa-v3-base"),
        ("DeBERTa-v3-base", "TF-IDF + LogReg"),
        ("NeoBERT", "TF-IDF + LogReg"),
    ]
    print("--- Held-Out Test (N=147) ---")
    for a, b in pairs_test:
        res = paired_bootstrap_test(gold_test, test_models[a], test_models[b])
        print(
            f"{a} vs {b}: "
            f"Delta={res['diff']:+.4f} 95%CI=[{res['diff_ci'][0]:+.4f}, {res['diff_ci'][1]:+.4f}] | "
            f"p(boot,2-sided)={res['p_two_sided']:.4f} | P(A>B)={res['win_rate_a']:.2%} | "
            f"McNemar(Exact): {res['mcnemar_n10']}:{res['mcnemar_n01']} (p={res['mcnemar_p']:.4f})"
        )

    pairs_val = [
        ("Qwen3-4B QLoRA", "Qwen3-4B Few-shot"),
        ("NeoBERT", "DeBERTa-v3-base"),
        ("NeoBERT", "Qwen3-4B QLoRA"),
    ]
    print("\n--- Validation (N=128) ---")
    for a, b in pairs_val:
        res = paired_bootstrap_test(gold_val, val_models[a], val_models[b])
        print(
            f"{a} vs {b}: "
            f"Delta={res['diff']:+.4f} 95%CI=[{res['diff_ci'][0]:+.4f}, {res['diff_ci'][1]:+.4f}] | "
            f"p(boot,2-sided)={res['p_two_sided']:.4f} | P(A>B)={res['win_rate_a']:.2%} | "
            f"McNemar(Exact): {res['mcnemar_n10']}:{res['mcnemar_n01']} (p={res['mcnemar_p']:.4f})"
        )

    print("\n================ 5. LENGTH-BUCKET ABLATION ON HELD-OUT TEST (N=147) ================")
    word_lens = [len(r["review_text"].split()) for r in test_rows]
    print(
        f"Test-147 word length | median={np.median(word_lens):.1f} | "
        f"mean={np.mean(word_lens):.1f} | P90={np.percentile(word_lens, 90):.1f} | max={max(word_lens)}"
    )

    # Check exact DeBERTa 512-token truncation count if cached locally
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", local_files_only=True)
        tok_lens = [len(tok.encode(r["review_text"], add_special_tokens=True)) for r in test_rows]
        n_trunc = sum(1 for t in tok_lens if t > 512)
        print(f"DeBERTa tokenizer (>512 tokens truncated): {n_trunc}/{len(test_rows)} ({n_trunc/len(test_rows):.2%}), max_tok={max(tok_lens)}")
    except Exception:
        pass

    buckets = [
        ("Short (1-20 words)", lambda w: w <= 20),
        ("Medium (21-100 words)", lambda w: 21 <= w <= 100),
        ("Long (>100 words)", lambda w: w > 100),
        ("Very Long (>250 words)", lambda w: w > 250),
    ]
    for b_name, cond in buckets:
        idxs = [i for i, w in enumerate(word_lens) if cond(w)]
        g_sub = [gold_test[i] for i in idxs]
        n_ops = sum(len(s) for s in g_sub)
        scores = []
        for m_name, p_sets in test_models.items():
            p_sub = [p_sets[i] for i in idxs]
            f1 = compute_metrics(g_sub, p_sub)["micro_f1"]
            scores.append(f"{m_name}={f1:.4f}")
        print(f"{b_name:<23} (n={len(idxs):>3}, ops={n_ops:>3}) | " + " | ".join(scores))

    print("\n================ 6. EMPTY-REVIEW HALLUCINATION BREAKDOWN (TEST-147) ================")
    for m_name, p_sets in test_models.items():
        halluc_counter = Counter()
        for g, p in zip(gold_test, p_sets):
            if len(g) == 0 and len(p) > 0:
                for lbl in p:
                    halluc_counter[lbl] += 1
        top_h = ", ".join(f"{a}:{s}({c})" for (a, s), c in halluc_counter.most_common(5))
        print(f"{m_name:<19} | total_spurious={sum(halluc_counter.values()):>2} | breakdown: {top_h or 'None'}")


if __name__ == "__main__":
    main()