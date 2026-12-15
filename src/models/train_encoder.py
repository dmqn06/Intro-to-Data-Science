from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

ALLOWED_ASPECTS = (
    "gameplay",
    "performance_bugs",
    "story",
    "graphics",
    "value_monetization",
    "audio",
)
ALLOWED_SENTIMENTS = ("positive", "negative", "neutral")
LABELS: list[tuple[str, str]] = [
    (a, s) for a in ALLOWED_ASPECTS for s in ALLOWED_SENTIMENTS
]
LABEL2ID: dict[tuple[str, str], int] = {pair: idx for idx, pair in enumerate(LABELS)}
ID2LABEL: dict[int, tuple[str, str]] = {idx: pair for idx, pair in enumerate(LABELS)}
NUM_LABELS = len(LABELS)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def encode_labels(opinions: list[dict[str, Any]]) -> list[float]:
    vec = [0.0] * NUM_LABELS
    for op in opinions:
        pair = (op["aspect"].strip().lower(), op["sentiment"].strip().lower())
        if pair in LABEL2ID:
            vec[LABEL2ID[pair]] = 1.0
    return vec


def compute_pos_weights(
    rows: list[dict[str, Any]],
    max_pos_weight: float = 5.0,
) -> torch.Tensor:
    y = np.array([encode_labels(r.get("opinions", [])) for r in rows], dtype=np.float32)
    pos = y.sum(axis=0)
    neg = len(rows) - pos
    weights = np.ones(NUM_LABELS, dtype=np.float32)
    for i in range(NUM_LABELS):
        if pos[i] > 0:
            weights[i] = min(neg[i] / pos[i], max_pos_weight)
        else:
            weights[i] = 1.0
    return torch.tensor(weights, dtype=torch.float32)


class SteamABSADataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        include_labels: bool = True,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_labels = include_labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        enc = self.tokenizer(
            row["review_text"],
            truncation=True,
            max_length=self.max_length,
        )
        if self.include_labels:
            enc["labels"] = encode_labels(row.get("opinions", []))
        return enc


class WeightedBCETrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        pos_weight: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.pos_weight = pos_weight

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.pos_weight is not None:
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(logits.device))
        else:
            loss_fn = nn.BCEWithLogitsLoss()
        loss = loss_fn(logits.float(), labels.float())
        return (loss, outputs) if return_outputs else loss


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def make_compute_metrics(default_threshold: float = 0.5):
    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        probs = sigmoid(logits)
        preds = (probs >= default_threshold).astype(int)
        y_true = labels.astype(int)

        micro_f1 = f1_score(y_true, preds, average="micro", zero_division=0)
        macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)

        # Binary pos/neg 12-class macro F1
        pos_neg_idx = [i for i, (_, s) in enumerate(LABELS) if s != "neutral"]
        macro_f1_pos_neg = f1_score(
            y_true[:, pos_neg_idx],
            preds[:, pos_neg_idx],
            average="macro",
            zero_division=0,
        )
        return {
            "micro_f1": round(float(micro_f1), 4),
            "macro_f1": round(float(macro_f1), 4),
            "macro_f1_pos_neg": round(float(macro_f1_pos_neg), 4),
        }

    return compute_metrics


def tune_global_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    grid_start: float = 0.20,
    grid_end: float = 0.80,
    step: float = 0.02,
) -> tuple[float, float]:
    best_th = 0.5
    best_f1 = -1.0
    th = grid_start
    while th <= grid_end + 1e-9:
        preds = (probs >= th).astype(int)
        score = float(f1_score(y_true, preds, average="micro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = round(th, 4)
        th += step
    return best_th, round(best_f1, 4)


def probs_to_predictions(
    rows: list[dict[str, Any]],
    probs: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for row, row_probs in zip(rows, probs):
        ops = []
        for idx, p in enumerate(row_probs):
            if p >= threshold:
                asp, sent = ID2LABEL[idx]
                ops.append({"aspect": asp, "sentiment": sent})
        ops.sort(key=lambda x: (x["aspect"], x["sentiment"]))
        outputs.append({"review_id": str(row["review_id"]), "opinions": ops})
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multi-label encoder (DeBERTa-v3 / ModernBERT) for Steam ABSA."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config file (e.g. configs/deberta_v3_base.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    t_cfg = cfg["training"]
    d_cfg = cfg["data"]
    o_cfg = cfg["output"]
    th_cfg = cfg.get("threshold", {})

    seed = int(t_cfg.get("seed", 42))
    seed_everything(seed)

    train_rows = load_jsonl(Path(d_cfg["train_path"]))
    val_rows = load_jsonl(Path(d_cfg["val_path"]))
    test_rows = load_jsonl(Path(d_cfg["test_path"]))

    
    max_length = int(t_cfg.get("max_length", 512))
    m_cfg = cfg.get("model", {})
    model_name = m_cfg.get("model_name") or cfg["model_name"]
    max_length = int(m_cfg.get("max_length", t_cfg.get("max_length", 512)))
    trust_remote_code = bool(m_cfg.get("trust_remote_code", cfg.get("trust_remote_code", False)))

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification",
    )

    use_bf16 = bool(t_cfg.get("bf16", False))
    use_fp16 = bool(t_cfg.get("fp16", False))
    if not use_bf16 and not use_fp16:
        model = model.float()

    if hasattr(model, "model") and hasattr(model.model, "freqs_cis"):
            import sys
            mod = sys.modules[model.model.__class__.__module__]
            if hasattr(mod, "precompute_freqs_cis"):
                cfg_m = model.config
                freqs = mod.precompute_freqs_cis(
                    cfg_m.hidden_size // cfg_m.num_attention_heads,
                    cfg_m.max_length,
                )
                model.model.register_buffer("freqs_cis", freqs, persistent=False)
                print("Recomputed NeoBERT RoPE freqs_cis successfully.")
    
    if "max_length" in model.config.__dict__:
            import json, os
            _orig_save_pretrained = model.config.__class__.save_pretrained
    
            def _patched_save_pretrained(self, save_directory, *args, **kwargs):
                saved_max_length = self.__dict__.pop("max_length", None)
                try:
                    result = _orig_save_pretrained(self, save_directory, *args, **kwargs)
                finally:
                    if saved_max_length is not None:
                        self.max_length = saved_max_length
                if saved_max_length is not None:
                    cfg_path = os.path.join(save_directory, "config.json")
                    if os.path.exists(cfg_path):
                        with open(cfg_path, "r", encoding="utf-8") as f:
                            cfg_data = json.load(f)
                        cfg_data["max_length"] = saved_max_length
                        with open(cfg_path, "w", encoding="utf-8") as f:
                            json.dump(cfg_data, f, indent=2, sort_keys=True)
                return result
    
            model.config.__class__.save_pretrained = _patched_save_pretrained
            print("Patched NeoBERT config.save_pretrained successfully.")
    train_ds = SteamABSADataset(train_rows, tokenizer, max_length=max_length, include_labels=True)
    val_ds = SteamABSADataset(val_rows, tokenizer, max_length=max_length, include_labels=True)
    test_ds = SteamABSADataset(test_rows, tokenizer, max_length=max_length, include_labels=False)

    pos_weight = None
    if t_cfg.get("use_pos_weight", True):
        max_pw = float(t_cfg.get("max_pos_weight", 5.0))
        pos_weight = compute_pos_weights(train_rows, max_pos_weight=max_pw)
        print(f"Using pos_weight (capped at {max_pw}): {pos_weight.round(decimals=2).tolist()}")

    model_dir = Path(o_cfg["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    eff_bs = int(t_cfg.get("batch_size", 8)) * int(t_cfg.get("grad_accum_steps", 2))
    total_steps = max(1, (len(train_ds) // eff_bs) * int(t_cfg.get("num_epochs", 8)))
    warmup_steps = int(total_steps * float(t_cfg.get("warmup_ratio", 0.1)))

    training_args = TrainingArguments(
        output_dir=str(model_dir),
        run_name=cfg.get("run_name", model_dir.name),
        seed=seed,
        num_train_epochs=float(t_cfg.get("num_epochs", 8)),
        per_device_train_batch_size=int(t_cfg.get("batch_size", 8)),
        per_device_eval_batch_size=int(t_cfg.get("eval_batch_size", 16)),
        gradient_accumulation_steps=int(t_cfg.get("grad_accum_steps", 2)),
        learning_rate=float(t_cfg.get("learning_rate", 2e-5)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        lr_scheduler_type=str(t_cfg.get("lr_scheduler_type", "cosine")),
        warmup_steps=warmup_steps,
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        bf16=bool(t_cfg.get("bf16", False)),
        fp16=bool(t_cfg.get("fp16", False)),
        gradient_checkpointing=bool(t_cfg.get("gradient_checkpointing", False)),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=20,
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        report_to="none",
        dataloader_num_workers=0,
        save_only_model=True,
        save_total_limit=1,
    )

    callbacks = []
    patience = int(t_cfg.get("early_stopping_patience", 3))
    if patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    trainer = WeightedBCETrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(float(th_cfg.get("default", 0.5))),
        callbacks=callbacks,
        pos_weight=pos_weight,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_time_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    # Save best model & tokenizer
    best_dir = model_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    # Predict on validation & tune threshold (ONLY on val)
    val_out = trainer.predict(val_ds)
    val_probs = sigmoid(val_out.predictions)
    val_y_true = np.array([encode_labels(r.get("opinions", [])) for r in val_rows], dtype=int)

    default_th = float(th_cfg.get("default", 0.5))
    if th_cfg.get("tune_on_val", True):
        best_th, best_val_f1 = tune_global_threshold(val_probs, val_y_true)
        print(f"Tuned threshold on Val: {best_th:.2f} (Val Micro-F1={best_val_f1:.4f})")
    else:
        best_th = default_th
        best_val_f1 = round(
            float(f1_score(val_y_true, (val_probs >= best_th).astype(int), average="micro", zero_division=0)),
            4,
        )

    val_preds = probs_to_predictions(val_rows, val_probs, threshold=best_th)
    save_jsonl(Path(o_cfg["val_pred_path"]), val_preds)

    # Predict on held-out test & measure latency
    t_inf = time.perf_counter()
    test_out = trainer.predict(test_ds)
    test_time_sec = round(time.perf_counter() - t_inf, 3)
    test_probs = sigmoid(test_out.predictions)
    test_preds = probs_to_predictions(test_rows, test_probs, threshold=best_th)
    save_jsonl(Path(o_cfg["test_pred_path"]), test_preds)

    summary = {
        "run_name": cfg.get("run_name", model_dir.name),
        "model_name": model_name,
        "max_length": max_length,
        "best_threshold_from_val": best_th,
        "val_micro_f1_at_best_threshold": best_val_f1,
        "train_time_sec": train_time_sec,
        "peak_vram_gb": peak_vram_gb,
        "test_inference_time_sec": test_time_sec,
        "test_latency_ms_per_review": round(test_time_sec / max(len(test_rows), 1) * 1000, 2),
        "train_loss": round(float(train_result.training_loss), 4),
    }

    metrics_path = Path(o_cfg["metrics_path"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n=== Training & Inference Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved Val preds  : {o_cfg['val_pred_path']}")
    print(f"Saved Test preds : {o_cfg['test_pred_path']}")


if __name__ == "__main__":
    main()