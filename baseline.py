"""
Phase 5 — Baseline Model
==========================
TF-IDF  →  OneVsRest Logistic Regression.

Purpose:
  1. Validate dataset quality.
  2. Validate label encoding.
  3. Establish a benchmark score before transformer training.

Expected Micro-F1: 0.45 – 0.65 (good dataset quality indicator).
"""
import time
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

import config
import utils
from dataset import MeSHTextDataset


def run():
    # ── Load vocabulary and splits ───────────────────────────────────────
    label2id = utils.load_label2id()
    num_labels = len(label2id)
    splits = utils.load_splits()

    print(f"Label vocabulary size: {num_labels}")
    print(f"Train PMIDs: {len(splits['train']):,}")
    print(f"Val   PMIDs: {len(splits['validation']):,}")
    print(f"Test  PMIDs: {len(splits['test']):,}")

    # ── Load data ────────────────────────────────────────────────────────
    print("\n-- Loading training data --")
    train_ds = MeSHTextDataset(splits["train"], label2id)
    print("-- Loading validation data --")
    val_ds = MeSHTextDataset(splits["validation"], label2id)
    print("-- Loading test data --")
    test_ds = MeSHTextDataset(splits["test"], label2id)

    # ── TF-IDF Vectorisation ─────────────────────────────────────────────
    print(f"\nFitting TF-IDF (max_features={config.TFIDF_MAX_FEATURES}, "
          f"ngram_range={config.TFIDF_NGRAM_RANGE})...")
    t0 = time.time()
    tfidf = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train = tfidf.fit_transform(train_ds.texts)
    X_val = tfidf.transform(val_ds.texts)
    X_test = tfidf.transform(test_ds.texts)
    print(f"TF-IDF done in {time.time() - t0:.1f}s  |  Feature matrix: {X_train.shape}")

    # ── Train OneVsRest Logistic Regression ──────────────────────────────
    print("\nTraining OneVsRest SGD Classifier (log loss) ...")
    t0 = time.time()
    clf = OneVsRestClassifier(
        SGDClassifier(
            loss="log_loss",
            max_iter=config.BASELINE_MAX_ITER,
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        ),
        n_jobs=-1,
    )
    clf.fit(X_train, train_ds.labels)
    print(f"Training done in {time.time() - t0:.1f}s")

    # ── Evaluate ─────────────────────────────────────────────────────────
    report = {}
    for name, X, y_true in [("validation", X_val, val_ds.labels), ("test", X_test, test_ds.labels)]:
        y_pred = clf.predict(X)
        y_prob = clf.decision_function(X)

        micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        micro_p = precision_score(y_true, y_pred, average="micro", zero_division=0)
        micro_r = recall_score(y_true, y_pred, average="micro", zero_division=0)

        # Precision@5 and Recall@5
        p5, r5 = precision_recall_at_k(y_prob, y_true, k=5)

        metrics = {
            "micro_f1": round(micro_f1, 4),
            "macro_f1": round(macro_f1, 4),
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "precision_at_5": round(p5, 4),
            "recall_at_5": round(r5, 4),
        }
        report[name] = metrics
        print(f"\n-- {name.upper()} Metrics --")
        for k, v in metrics.items():
            print(f"  {k:<20} {v:.4f}")

    utils.save_json(report, config.BASELINE_REPORT_PATH)
    print(f"\n[OK] Baseline report saved to {config.BASELINE_REPORT_PATH}")
    return report


def precision_recall_at_k(scores: np.ndarray, y_true: np.ndarray, k: int = 5):
    """
    Compute average Precision@K and Recall@K across all samples.
    """
    n_samples = scores.shape[0]
    precisions = []
    recalls = []
    for i in range(n_samples):
        top_k_idx = np.argsort(scores[i])[::-1][:k]
        true_set = set(np.where(y_true[i] == 1)[0])
        if not true_set:
            continue
        hits = sum(1 for idx in top_k_idx if idx in true_set)
        precisions.append(hits / k)
        recalls.append(hits / len(true_set))
    return np.mean(precisions), np.mean(recalls)


if __name__ == "__main__":
    run()
