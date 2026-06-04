"""
Phase 6 / 7 / 8 — Transformer Training
========================================
Fine-tune PubMedBERT for multi-label MeSH classification.

Architecture:
    PubMedBERT → Dropout → Linear(hidden, num_labels) → Sigmoid

Loss: BCEWithLogitsLoss (with optional Major/Minor weighting)
Supports:
  - Mixed-precision (FP16)
  - Gradient accumulation
  - Incremental label strategies (top_k)
  - Major/Minor topic weighting via pos_weight
"""
import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

import config
import utils
from dataset import MeSHDataset


# ═════════════════════════════════════════════════════════════════════════════
# Model
# ═════════════════════════════════════════════════════════════════════════════

class MeSHClassifier(nn.Module):
    """PubMedBERT + linear head for multi-label MeSH prediction."""

    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)

        loss = None
        if labels is not None:
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logits, labels)

        return {"loss": loss, "logits": logits}


# ═════════════════════════════════════════════════════════════════════════════
# Training Loop
# ═════════════════════════════════════════════════════════════════════════════

def run(
    top_k: int = None,
    num_epochs: int = None,
    batch_size: int = None,
    lr: float = None,
    weighted: bool = True,
    resume_from: str = None,
):
    """
    Train PubMedBERT on the MeSH classification task.

    Args:
        top_k:       Number of top labels to use. Defaults to config.TOP_K_LABELS.
        num_epochs:  Override for config.NUM_EPOCHS.
        batch_size:  Override for config.BATCH_SIZE.
        lr:          Override for config.LEARNING_RATE.
        weighted:    Use Major/Minor label weighting.
        resume_from: Path to checkpoint to resume training from.
    """
    top_k = top_k or config.TOP_K_LABELS
    num_epochs = num_epochs or config.NUM_EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    lr = lr or config.LEARNING_RATE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ── Load vocabulary and splits ───────────────────────────────────────
    label2id = utils.load_label2id(top_k=top_k)
    id2label = utils.load_id2label(top_k=top_k)
    num_labels = len(label2id)
    splits = utils.load_splits()

    print(f"\nLabel vocabulary: {num_labels} labels (top {top_k})")
    print(f"Train:      {len(splits['train']):,}")
    print(f"Validation: {len(splits['validation']):,}")

    # ── Tokenizer ────────────────────────────────────────────────────────
    print(f"Loading tokenizer: {config.MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # ── Datasets ─────────────────────────────────────────────────────────
    print("\n-- Creating datasets --")
    train_ds = MeSHDataset(splits["train"], label2id, tokenizer, weighted=weighted)
    val_ds = MeSHDataset(splits["validation"], label2id, tokenizer, weighted=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # ── Model ────────────────────────────────────────────────────────────
    print(f"\nInitialising MeSHClassifier ({config.MODEL_NAME}, {num_labels} labels)")
    model = MeSHClassifier(config.MODEL_NAME, num_labels)

    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        model.load_state_dict(torch.load(resume_from, map_location=device))

    model.to(device)

    # ── Optimiser & Scheduler ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY
    )
    total_steps = len(train_loader) * num_epochs // config.GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.amp.GradScaler("cuda") if config.FP16 and device.type == "cuda" else None

    # ── Training ─────────────────────────────────────────────────────────
    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_micro_f1": []}

    run_name = f"top{top_k}_ep{num_epochs}_bs{batch_size}"
    save_dir = config.MODELS_DIR / run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Starting training: {run_name}")
    print(f"  Epochs: {num_epochs}  Batch: {batch_size}  LR: {lr}")
    print(f"  Grad accum: {config.GRADIENT_ACCUMULATION_STEPS}  FP16: {config.FP16}")
    print(f"  Save dir: {save_dir}")
    print(f"{'='*60}\n")

    for epoch in range(num_epochs):
        # ── Train epoch ──────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if scaler:
                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids, attention_mask, labels)
                    loss = outputs["loss"] / config.GRADIENT_ACCUMULATION_STEPS
                scaler.scale(loss).backward()
            else:
                outputs = model(input_ids, attention_mask, labels)
                loss = outputs["loss"] / config.GRADIENT_ACCUMULATION_STEPS
                loss.backward()

            epoch_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS

            if (step + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            pbar.set_postfix(loss=f"{loss.item() * config.GRADIENT_ACCUMULATION_STEPS:.4f}")

        avg_train_loss = epoch_loss / len(train_loader)
        history["train_loss"].append(round(avg_train_loss, 5))

        # ── Validation epoch ─────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids, attention_mask, labels)
                val_loss += outputs["loss"].item()

                probs = torch.sigmoid(outputs["logits"]).cpu().numpy()
                all_preds.append(probs)
                all_labels.append(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        history["val_loss"].append(round(avg_val_loss, 5))

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        preds_binary = (all_preds > config.DEFAULT_THRESHOLD).astype(int)
        labels_binary = (all_labels > 0).astype(int)

        from sklearn.metrics import f1_score
        micro_f1 = f1_score(labels_binary, preds_binary, average="micro", zero_division=0)
        history["val_micro_f1"].append(round(micro_f1, 5))

        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.5f}")
        print(f"  Val Loss:   {avg_val_loss:.5f}")
        print(f"  Val Micro-F1: {micro_f1:.4f}")

        # ── Checkpoint best model ────────────────────────────────────
        if micro_f1 > best_val_f1:
            best_val_f1 = micro_f1
            best_path = save_dir / "best_model.pt"
            torch.save(model.state_dict(), best_path)
            tokenizer.save_pretrained(save_dir / "tokenizer")
            print(f"  * New best model saved (F1={micro_f1:.4f})")

    # ── Save final model & training history ──────────────────────────────
    torch.save(model.state_dict(), save_dir / "final_model.pt")
    utils.save_json(history, save_dir / "training_history.json")
    utils.save_json(
        {"num_labels": num_labels, "top_k": top_k, "model_name": config.MODEL_NAME},
        save_dir / "model_config.json",
    )

    print(f"\n[OK] Training complete. Best Val Micro-F1: {best_val_f1:.4f}")
    print(f"  Models saved in: {save_dir}")
    return history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train PubMedBERT MeSH classifier")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-weight", action="store_true", help="Disable Major/Minor weighting")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()

    run(
        top_k=args.top_k,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weighted=not args.no_weight,
        resume_from=args.resume,
    )
