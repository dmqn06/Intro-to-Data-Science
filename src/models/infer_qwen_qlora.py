import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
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

SYSTEM_PROMPT = """You are an Aspect-Based Sentiment Analysis (ABSA) annotator for Steam game reviews.
Extract all explicitly mentioned opinions using ONLY these 6 aspects:
gameplay, performance_bugs, story, graphics, value_monetization, audio.
And ONLY these 3 sentiments: positive, negative, neutral.
Return ONLY a valid JSON array of objects: [{"aspect": "...", "sentiment": "..."}]. Return [] if no specific aspect is mentioned."""


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def truncate_review(text: str, tokenizer, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def build_prompt(review_text: str, tokenizer, max_review_tokens: int) -> str:
    clipped = truncate_review(review_text, tokenizer, max_review_tokens)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Review:\n{clipped}"},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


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

    seen, opinions = set(), []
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


def run_batched_inference(rows, model, tokenizer, max_review_tokens, max_new_tokens, batch_size, desc):
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    prompts = [build_prompt(r["review_text"], tokenizer, max_review_tokens) for r in rows]
    lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    sorted_indices = sorted(range(len(rows)), key=lambda i: lengths[i], reverse=True)

    preds = [None] * len(rows)
    parse_errors = 0
    t0 = time.perf_counter()

    with tqdm(total=len(rows), desc=desc) as pbar:
        for start in range(0, len(sorted_indices), batch_size):
            batch_idx = sorted_indices[start : start + batch_size]
            batch_prompts = [prompts[i] for i in batch_idx]

            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            decoded = tokenizer.batch_decode(out[:, input_len:], skip_special_tokens=True)
            for idx, raw_reply in zip(batch_idx, decoded):
                opinions, is_err = parse_opinions(raw_reply)
                if is_err:
                    parse_errors += 1
                preds[idx] = {"review_id": rows[idx]["review_id"], "opinions": opinions}
            pbar.update(len(batch_idx))

    tokenizer.padding_side = orig_padding_side
    return preds, time.perf_counter() - t0, parse_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-dir", default="outputs/models/qwen3_4b_qlora/best")
    parser.add_argument("--val-path", default="data/labeled/steam_absa_1k_v1/splits/val.jsonl")
    parser.add_argument("--test-path", default="data/labeled/steam_absa_1k_v1/formatted_6aspects_final/dev_150.jsonl")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    model_name = "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    torch.cuda.reset_peak_memory_stats()
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()
    model.config.use_cache = True
    model.generation_config.do_sample = False
    for attr in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, attr):
            setattr(model.generation_config, attr, None)

    val_rows = load_jsonl(args.val_path)
    test_rows = load_jsonl(args.test_path)

    val_preds, val_sec, val_errs = run_batched_inference(
        val_rows, model, tokenizer, 1024, 256, args.batch_size, "Qwen3-4B QLoRA (Val-128)"
    )
    save_jsonl(val_preds, "outputs/preds/qwen3_4b_qlora_val.jsonl")

    test_preds, test_sec, test_errs = run_batched_inference(
        test_rows, model, tokenizer, 1024, 256, args.batch_size, "Qwen3-4B QLoRA (Test-147)"
    )
    save_jsonl(test_preds, "outputs/preds/qwen3_4b_qlora_test.jsonl")

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    summary = {
        "run_name": "qwen3_4b_qlora",
        "model_name": model_name,
        "max_review_tokens": 1024,
        "lora_r": 16,
        "lora_alpha": 32,
        "epochs_completed": 3,
        "best_epoch": 3.0,
        "best_val_loss": 0.0954,
        "train_time_sec_3epochs": 4017.0,
        "inference_peak_vram_gb": round(peak_vram, 3),
        "val_reviews": len(val_rows),
        "val_inference_time_sec": round(val_sec, 3),
        "val_latency_ms_per_review": round(val_sec * 1000 / len(val_rows), 2),
        "val_json_parse_errors": val_errs,
        "val_json_valid_rate": round(1.0 - val_errs / len(val_rows), 4),
        "test_reviews": len(test_rows),
        "test_inference_time_sec": round(test_sec, 3),
        "test_latency_ms_per_review": round(test_sec * 1000 / len(test_rows), 2),
        "test_json_parse_errors": test_errs,
        "test_json_valid_rate": round(1.0 - test_errs / len(test_rows), 4),
    }

    Path("outputs/reports").mkdir(parents=True, exist_ok=True)
    with open("outputs/reports/qwen3_4b_qlora_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Qwen3-4B QLoRA (Epoch 3 Best) Inference Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()