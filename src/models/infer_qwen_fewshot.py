import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

VALID_ASPECTS = {
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
}
VALID_SENTIMENTS = {"positive", "negative", "neutral"}

SYSTEM_PROMPT = """You are an expert Aspect-Based Sentiment Analysis (ABSA) annotator for Steam game reviews.

Extract all explicitly mentioned opinions using ONLY these 6 aspects:
- gameplay: mechanics, combat, controls, difficulty, pacing, replayability, level/mission design, multiplayer/co-op feel
- performance_bugs: FPS, lag, stuttering, crashes, glitches, bugs, optimization, system requirements, server/connection issues
- story: plot, narrative, writing, dialogue, characters, lore, worldbuilding
- graphics: visuals, art style, animations, lighting, textures, UI visual quality
- value_monetization: price, sale/discount, worth the money, playtime for cost, DLCs, microtransactions, pay-to-win
- audio: soundtrack, music, sound effects, voice acting

And ONLY these 3 sentiments:
- positive
- negative
- neutral (use when the reviewer expresses mixed, lukewarm, or purely factual/balanced feelings about that aspect)

Strict rules:
1. Return ONLY a valid JSON array of objects: [{"aspect": "...", "sentiment": "..."}]. No markdown, no explanation.
2. Do NOT extract any opinion from generic praise, generic hate, jokes, or recommendations (e.g., "great game", "10/10", "trash", "worth playing") unless a specific aspect above is clearly mentioned. Return [] in those cases.
3. Only include aspects that are actually mentioned in the review. Do not hallucinate or infer unmentioned aspects.
4. Keep each (aspect, sentiment) pair unique."""

FEW_SHOT_EXAMPLES = [
    (
        "10/10 would recommend, best game I played this year!",
        "[]",
    ),
    (
        "Combat feels super fluid and the soundtrack slaps, but it crashes to desktop every 20 minutes on my PC.",
        '[{"aspect": "gameplay", "sentiment": "positive"}, {"aspect": "audio", "sentiment": "positive"}, {"aspect": "performance_bugs", "sentiment": "negative"}]',
    ),
    (
        "Gorgeous art style and emotional characters. The story drags a bit in the middle though, nothing amazing or terrible.",
        '[{"aspect": "graphics", "sentiment": "positive"}, {"aspect": "story", "sentiment": "neutral"}]',
    ),
    (
        "Fun game, definitely not for low-end laptops. Way too overpriced at $70 with day-one paid DLC.",
        '[{"aspect": "performance_bugs", "sentiment": "negative"}, {"aspect": "value_monetization", "sentiment": "negative"}]',
    ),
    (
        "Controls are clunky and the voice acting is stiff, though I got it for $5 on sale so I can't complain about the price.",
        '[{"aspect": "gameplay", "sentiment": "negative"}, {"aspect": "audio", "sentiment": "negative"}, {"aspect": "value_monetization", "sentiment": "positive"}]',
    ),
]


def load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_messages(review_text: str):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_text, ex_json in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Review:\n{ex_text}"})
        messages.append({"role": "assistant", "content": ex_json})
    messages.append({"role": "user", "content": f"Review:\n{review_text}"})
    return messages


def parse_opinions(raw_text: str):
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if not match:
        return [], True

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return [], True

    if not isinstance(data, list):
        return [], True

    seen = set()
    opinions = []
    for item in data:
        if not isinstance(item, dict):
            continue
        aspect = str(item.get("aspect", "")).strip().lower()
        sentiment = str(item.get("sentiment", "")).strip().lower()
        if aspect in VALID_ASPECTS and sentiment in VALID_SENTIMENTS:
            key = (aspect, sentiment)
            if key not in seen:
                seen.add(key)
                opinions.append({"aspect": aspect, "sentiment": sentiment})

    return opinions, False


def truncate_review(text: str, tokenizer, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def run_split(rows, model, tokenizer, max_review_tokens: int, max_new_tokens: int, desc: str):
    preds = []
    parse_errors = 0
    t0 = time.perf_counter()

    for row in tqdm(rows, desc=desc):
        review_text = truncate_review(row["review_text"], tokenizer, max_review_tokens)
        messages = build_messages(review_text)
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
        opinions, is_err = parse_opinions(raw_reply)
        if is_err:
            parse_errors += 1

        preds.append(
            {
                "review_id": row["review_id"],
                "opinions": opinions,
            }
        )

    elapsed = time.perf_counter() - t0
    return preds, elapsed, parse_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--val-only", action="store_true", help="Only run inference on Val split")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    o_cfg = cfg["output"]

    model_name = m_cfg["model_name"]
    max_review_tokens = int(m_cfg.get("max_review_tokens", 1024))
    max_new_tokens = int(m_cfg.get("max_new_tokens", 256))

    bnb_config = None
    if m_cfg.get("load_in_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()
    model.generation_config.do_sample = False
    for attr in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, attr):
            setattr(model.generation_config, attr, None)

    torch.cuda.reset_peak_memory_stats()

    val_rows = load_jsonl(d_cfg["val_path"])
    val_preds, val_sec, val_errs = run_split(
        val_rows, model, tokenizer, max_review_tokens, max_new_tokens, desc="Qwen3-4B Few-shot (Val)"
    )
    save_jsonl(val_preds, o_cfg["val_pred_path"])

    summary = {
        "run_name": cfg["run_name"],
        "model_name": model_name,
        "max_review_tokens": max_review_tokens,
        "val_reviews": len(val_rows),
        "val_inference_time_sec": round(val_sec, 3),
        "val_latency_ms_per_review": round(val_sec * 1000 / len(val_rows), 2),
        "val_json_parse_errors": val_errs,
        "val_json_valid_rate": round(1.0 - val_errs / len(val_rows), 4),
    }

    if not args.val_only and d_cfg.get("test_path"):
        test_rows = load_jsonl(d_cfg["test_path"])
        test_preds, test_sec, test_errs = run_split(
            test_rows, model, tokenizer, max_review_tokens, max_new_tokens, desc="Qwen3-4B Few-shot (Test)"
        )
        save_jsonl(test_preds, o_cfg["test_pred_path"])
        summary.update(
            {
                "test_reviews": len(test_rows),
                "test_inference_time_sec": round(test_sec, 3),
                "test_latency_ms_per_review": round(test_sec * 1000 / len(test_rows), 2),
                "test_json_parse_errors": test_errs,
                "test_json_valid_rate": round(1.0 - test_errs / len(test_rows), 4),
            }
        )

    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    Path(o_cfg["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
    with open(o_cfg["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Few-shot Inference Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved Val preds : {o_cfg['val_pred_path']}")
    if not args.val_only and d_cfg.get("test_path"):
        print(f"Saved Test preds: {o_cfg['test_pred_path']}")


if __name__ == "__main__":
    main()