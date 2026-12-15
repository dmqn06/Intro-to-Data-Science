import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
import yaml
from peft import (
    LoraConfig,
    get_peft_model,
    load_peft_weights,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

ASPECT_ORDER = [
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
]
VALID_ASPECTS = set(ASPECT_ORDER)
VALID_SENTIMENTS = {"positive", "negative", "neutral"}

SYSTEM_PROMPT = """You are an Aspect-Based Sentiment Analysis (ABSA) annotator for Steam game reviews.
Extract all explicitly mentioned opinions using ONLY these 6 aspects:
gameplay, performance_bugs, story, graphics, value_monetization, audio.
And ONLY these 3 sentiments: positive, negative, neutral.
Return ONLY a valid JSON array of objects: [{"aspect": "...", "sentiment": "..."}]. Return [] if no specific aspect is mentioned."""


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


def truncate_review(text: str, tokenizer, max_tokens: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text
    return tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)


def clean_gold_opinions(opinions):
    seen = set()
    cleaned = []
    for item in opinions or []:
        aspect = str(item.get("aspect", "")).strip().lower()
        sentiment = str(item.get("sentiment", "")).strip().lower()
        if aspect in VALID_ASPECTS and sentiment in VALID_SENTIMENTS:
            key = (aspect, sentiment)
            if key not in seen:
                seen.add(key)
                cleaned.append({"aspect": aspect, "sentiment": sentiment})
    cleaned.sort(key=lambda x: (ASPECT_ORDER.index(x["aspect"]), x["sentiment"]))
    return cleaned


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


class QLoRAABSADataset(Dataset):
    def __init__(self, rows, tokenizer, max_review_tokens: int):
        self.samples = []
        eos_id = tokenizer.eos_token_id

        for row in rows:
            prompt = build_prompt(row["review_text"], tokenizer, max_review_tokens)
            target_json = json.dumps(clean_gold_opinions(row.get("opinions", [])), ensure_ascii=False)

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(target_json, add_special_tokens=False) + [eos_id]

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids
            attention_mask = [1] * len(input_ids)

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class CompletionDataCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            max_len = math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of

        batch_input_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


class SaveBestAdapterCallback(TrainerCallback):
    def __init__(self, best_dir: str):
        self.best_dir = Path(best_dir)
        self.best_loss = float("inf")
        self.best_epoch = None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if not metrics or "eval_loss" not in metrics or model is None:
            return
        eval_loss = float(metrics["eval_loss"])
        if eval_loss < self.best_loss:
            self.best_loss = eval_loss
            self.best_epoch = round(float(state.epoch or 0.0), 2)
            self.best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(self.best_dir))
            print(f"\n[Best Adapter Saved] epoch={self.best_epoch} | eval_loss={eval_loss:.4f} -> {self.best_dir}")


def run_batched_inference(
    rows, model, tokenizer, max_review_tokens: int, max_new_tokens: int, batch_size: int, desc: str
):
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True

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

            gen_tokens = out[:, input_len:]
            decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)

            for idx, raw_reply in zip(batch_idx, decoded):
                opinions, is_err = parse_opinions(raw_reply)
                if is_err:
                    parse_errors += 1
                preds[idx] = {
                    "review_id": rows[idx]["review_id"],
                    "opinions": opinions,
                }

            pbar.update(len(batch_idx))

    tokenizer.padding_side = orig_padding_side
    elapsed = time.perf_counter() - t0
    return preds, elapsed, parse_errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    d_cfg = cfg["data"]
    m_cfg = cfg["model"]
    l_cfg = cfg["lora"]
    t_cfg = cfg["train"]
    o_cfg = cfg["output"]

    set_seed(int(t_cfg.get("seed", 42)))

    model_name = m_cfg["model_name"]
    max_review_tokens = int(m_cfg.get("max_review_tokens", 1024))
    max_new_tokens = int(m_cfg.get("max_new_tokens", 256))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(d_cfg["train_path"])
    val_rows = load_jsonl(d_cfg["val_path"])
    test_rows = load_jsonl(d_cfg["test_path"]) if d_cfg.get("test_path") else []

    train_ds = QLoRAABSADataset(train_rows, tokenizer, max_review_tokens)
    val_ds = QLoRAABSADataset(val_rows, tokenizer, max_review_tokens)

    max_seq = max(len(x["input_ids"]) for x in train_ds.samples)
    avg_seq = sum(len(x["input_ids"]) for x in train_ds.samples) / len(train_ds.samples)
    print(f"Dataset ready | train={len(train_ds)}, val={len(val_ds)}, test={len(test_rows)}")
    print(f"Train seq tokens | avg={avg_seq:.1f}, max={max_seq}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print(f"Loading {model_name} in 4-bit NF4...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        r=int(l_cfg["r"]),
        lora_alpha=int(l_cfg["alpha"]),
        lora_dropout=float(l_cfg["dropout"]),
        target_modules=l_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    batch_size = int(t_cfg["batch_size"])
    grad_accum = int(t_cfg["grad_accum_steps"])
    epochs = int(t_cfg["epochs"])
    steps_per_epoch = math.ceil(len(train_ds) / (batch_size * grad_accum))
    warmup_steps = max(1, int(steps_per_epoch * epochs * float(t_cfg.get("warmup_ratio", 0.06))))

    model_dir = Path(o_cfg["model_dir"])
    best_dir = model_dir / "best"
    best_callback = SaveBestAdapterCallback(str(best_dir))

    training_args = TrainingArguments(
        output_dir=str(model_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        warmup_steps=warmup_steps,
        lr_scheduler_type=t_cfg.get("lr_scheduler_type", "cosine"),
        bf16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=int(t_cfg.get("logging_steps", 10)),
        report_to="none",
        remove_unused_columns=False,
        seed=int(t_cfg.get("seed", 42)),
    )

    collator = CompletionDataCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[best_callback],
    )

    torch.cuda.reset_peak_memory_stats()
    t_train_start = time.perf_counter()
    train_result = trainer.train()
    train_sec = time.perf_counter() - t_train_start
    train_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    if best_dir.exists():
        print(f"\nReloading best LoRA adapter from {best_dir} (epoch {best_callback.best_epoch})...")
        best_weights = load_peft_weights(str(best_dir))
        set_peft_model_state_dict(model, best_weights)
        tokenizer.save_pretrained(str(best_dir))

    model.generation_config.do_sample = False
    for attr in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, attr):
            setattr(model.generation_config, attr, None)

    eval_batch_size = int(t_cfg.get("eval_batch_size", 4))

    val_preds, val_sec, val_errs = run_batched_inference(
        val_rows, model, tokenizer, max_review_tokens, max_new_tokens, eval_batch_size, desc="Qwen3-4B QLoRA (Val)"
    )
    save_jsonl(val_preds, o_cfg["val_pred_path"])

    summary = {
        "run_name": cfg["run_name"],
        "model_name": model_name,
        "max_review_tokens": max_review_tokens,
        "lora_r": int(l_cfg["r"]),
        "lora_alpha": int(l_cfg["alpha"]),
        "epochs": epochs,
        "best_epoch": best_callback.best_epoch,
        "best_val_loss": round(best_callback.best_loss, 4),
        "train_loss": round(float(train_result.training_loss), 4),
        "train_time_sec": round(train_sec, 2),
        "peak_vram_gb": round(train_peak_vram, 3),
        "val_inference_time_sec": round(val_sec, 3),
        "val_latency_ms_per_review": round(val_sec * 1000 / len(val_rows), 2),
        "val_json_parse_errors": val_errs,
        "val_json_valid_rate": round(1.0 - val_errs / len(val_rows), 4),
    }

    if test_rows:
        test_preds, test_sec, test_errs = run_batched_inference(
            test_rows, model, tokenizer, max_review_tokens, max_new_tokens, eval_batch_size, desc="Qwen3-4B QLoRA (Test)"
        )
        save_jsonl(test_preds, o_cfg["test_pred_path"])
        summary.update(
            {
                "test_inference_time_sec": round(test_sec, 3),
                "test_latency_ms_per_review": round(test_sec * 1000 / len(test_rows), 2),
                "test_json_parse_errors": test_errs,
                "test_json_valid_rate": round(1.0 - test_errs / len(test_rows), 4),
            }
        )

    Path(o_cfg["metrics_path"]).parent.mkdir(parents=True, exist_ok=True)
    with open(o_cfg["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== QLoRA Training & Inference Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved Best Adapter: {best_dir}")
    print(f"Saved Val preds   : {o_cfg['val_pred_path']}")
    if test_rows:
        print(f"Saved Test preds  : {o_cfg['test_pred_path']}")


if __name__ == "__main__":
    main()