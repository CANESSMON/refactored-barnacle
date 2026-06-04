"""
Phase 10 — Evaluation
======================
Comprehensive evaluation metrics for the MeSH prediction model.

Metrics computed:
  - Micro F1, Macro F1
  - Precision@K, Recall@K  (K = 5, 10)
  - nDCG@K
  - Top missed labels report
  - Top false positive labels report
"""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import Counter
from tqdm import tqdm

import config
import utils
from dataset import MeSHDataset
from train import MeSHClassifier


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray) -> dict:
    """Compute all evaluation metrics."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    metrics = {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
    }

    # Precision@K and Recall@K
    for k in [5, 10]:
        p, r = precision_recall_at_k(y_probs, y_true, k)
        metrics[f"precision_at_{k}"] = p
        metrics[f"recall_at_{k}"] = r

    # nDCG@K
    for k in [5, 10]:
        metrics[f"ndcg_at_{k}"] = ndcg_at_k(y_probs, y_true, k)

    # Round all values
    metrics = {k: round(v, 4) for k, v in metrics.items()}
    return metrics


def precision_recall_at_k(scores, y_true, k):
    """Average Precision@K and Recall@K."""
    n = scores.shape[0]
    precs, recs = [], []
    for i in range(n):
        top_k = np.argsort(scores[i])[::-1][:k]
        true_set = set(np.where(y_true[i] == 1)[0])
        if not true_set:
            continue
        hits = sum(1 for j in top_k if j in true_set)
        precs.append(hits / k)
        recs.append(hits / len(true_set))
    return np.mean(precs), np.mean(recs)


def ndcg_at_k(scores, y_true, k):
    """Average nDCG@K across samples."""
    n = scores.shape[0]
    ndcgs = []
    for i in range(n):
        top_k = np.argsort(scores[i])[::-1][:k]
        true_set = set(np.where(y_true[i] == 1)[0])
        if not true_set:
            continue
        dcg = sum(
            (1.0 if top_k[j] in true_set else 0.0) / np.log2(j + 2)
            for j in range(k)
        )
        ideal_k = min(k, len(true_set))
        idcg = sum(1.0 / np.log2(j + 2) for j in range(ideal_k))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return np.mean(ndcgs)


def error_analysis(y_true, y_pred, id2label, top_n=20):
    """
    Generate:
      - Top missed labels (false negatives)
      - Top false positive labels
    """
    fn_counter = Counter()
    fp_counter = Counter()

    for i in range(y_true.shape[1]):
        fn = int(np.sum((y_true[:, i] == 1) & (y_pred[:, i] == 0)))
        fp = int(np.sum((y_true[:, i] == 0) & (y_pred[:, i] == 1)))
        label_name = id2label.get(str(i), f"idx_{i}")
        fn_counter[label_name] = fn
        fp_counter[label_name] = fp

    return {
        "top_missed_labels": [
            {"mesh_id": k, "false_negatives": v}
            for k, v in fn_counter.most_common(top_n)
        ],
        "top_false_positives": [
            {"mesh_id": k, "false_positives": v}
            for k, v in fp_counter.most_common(top_n)
        ],
    }


def evaluate_model(model_dir: str = None, split: str = "test", threshold: float = None):
    """
    Load a trained model and run full evaluation on the specified split.

    Args:
        model_dir: Path to the model directory (contains best_model.pt, model_config.json).
        split:     'validation' or 'test'.
        threshold: Classification threshold. Defaults to config.DEFAULT_THRESHOLD.
    """
    if threshold is None:
        # Try to load optimised threshold
        try:
            th_report = utils.load_json(config.THRESHOLD_REPORT_PATH)
            threshold = th_report.get("best_threshold", config.DEFAULT_THRESHOLD)
            print(f"Using optimised threshold: {threshold}")
        except FileNotFoundError:
            threshold = config.DEFAULT_THRESHOLD
            print(f"Using default threshold: {threshold}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Resolve model directory ──────────────────────────────────────────
    if model_dir is None:
        # Find the latest model directory
        dirs = sorted(config.MODELS_DIR.iterdir())
        if not dirs:
            print("ERROR: No model directories found. Run train.py first.")
            return
        model_dir = dirs[-1]
    else:
        from pathlib import Path
        model_dir = Path(model_dir)

    print(f"Model directory: {model_dir}")

    model_cfg = utils.load_json(model_dir / "model_config.json")
    num_labels = model_cfg["num_labels"]
    top_k = model_cfg["top_k"]

    # ── Load vocabulary, splits, dataset ─────────────────────────────────
    label2id = utils.load_label2id(top_k=top_k)
    id2label = utils.load_id2label(top_k=top_k)
    splits = utils.load_splits()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")

    print(f"Loading {split} dataset...")
    ds = MeSHDataset(splits[split], label2id, tokenizer, weighted=False)
    loader = DataLoader(ds, batch_size=config.EVAL_BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Load model ───────────────────────────────────────────────────────
    model = MeSHClassifier(config.MODEL_NAME, num_labels)
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device))
    model.to(device)
    model.eval()

    # ── Inference ────────────────────────────────────────────────────────
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs["logits"]).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_labels_binary = (all_labels > 0).astype(int)
    all_preds = (all_probs > threshold).astype(int)

    # ── Compute metrics ──────────────────────────────────────────────────
    metrics = compute_metrics(all_labels_binary, all_preds, all_probs)
    errors = error_analysis(all_labels_binary, all_preds, id2label)

    report = {
        "split": split,
        "threshold": threshold,
        "num_labels": num_labels,
        "num_samples": len(all_probs),
        "metrics": metrics,
        **errors,
    }

    print(f"\n{'='*50}")
    print(f"  {split.upper()} EVALUATION RESULTS")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<25} {v:.4f}")

    print(f"\n  Top 5 Missed Labels:")
    for item in errors["top_missed_labels"][:5]:
        print(f"    {item['mesh_id']:<15} FN={item['false_negatives']:,}")

    print(f"\n  Top 5 False Positives:")
    for item in errors["top_false_positives"][:5]:
        print(f"    {item['mesh_id']:<15} FP={item['false_positives']:,}")

    save_path = config.REPORTS_DIR / f"eval_{split}_report.json"
    utils.save_json(report, save_path)
    print(f"\n[OK] Report saved to {save_path}")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate MeSH prediction model")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    evaluate_model(model_dir=args.model_dir, split=args.split, threshold=args.threshold)
