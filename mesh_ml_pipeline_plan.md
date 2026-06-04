# MeSH Auto-Indexing Model — Implementation Plan & Results

## Project Structure

```
mesh_predictor/
├── config.py                  # Central configuration (paths, hyperparameters)
├── utils.py                   # MongoDB access, label encoding, I/O helpers
├── data_analysis.py           # Phase 1: Dataset statistics
├── build_vocabulary.py        # Phase 2: label2id / id2label mappings
├── build_splits.py            # Phase 3: Train / Val / Test splits
├── dataset.py                 # Phase 4: PyTorch Dataset + Label Encoding
├── baseline.py                # Phase 5: TF-IDF + SGD baseline
├── train.py                   # Phase 6/7/8: PubMedBERT fine-tuning
├── evaluate.py                # Phase 10: Full evaluation suite
├── optimize_threshold.py      # Phase 11: Threshold optimisation
├── inference.py               # Phase 12: Inference service + CLI demo
├── run_pipeline.py            # Orchestrator
├── requirements.txt
├── data/                      # Generated artifacts
│   ├── label2id.json
│   ├── id2label.json
│   ├── label_frequencies.json
│   └── splits.json
├── models/                    # Saved model checkpoints
└── reports/                   # Evaluation reports
    ├── data_analysis_report.json
    └── baseline_report.json
```

---

## Phase Execution Status

| Phase | Description | Status | Key Results |
| :--- | :--- | :--- | :--- |
| **1** | Data Analysis | Done | 367,073 articles, 20,818 unique MeSH terms |
| **2** | Label Vocabulary | Done | Top 500 labels -> 74.8% annotation coverage |
| **3** | Data Splits | Done | 293,658 / 36,707 / 36,708 (80/10/10) |
| **4** | Label Encoding | Done | Multi-hot + Major/Minor weighting ready |
| **5** | Baseline Model | Done | **Micro-F1 = 0.5502** (test) |
| **6** | Transformer Training | Ready | PubMedBERT architecture coded |
| **7** | Incremental Labels | Ready | top_k configurable: 500->2000->5000->full |
| **8** | Major/Minor Weighting | Ready | Integrated into dataset + loss |
| **9** | Hierarchical Learning | Deferred | Post-baseline implementation |
| **10** | Evaluation | Ready | F1, P@K, R@K, nDCG, error analysis |
| **11** | Threshold Optimisation | Ready | Sweep 0.10 - 0.75 |
| **12** | Inference Service | Ready | MeSHPredictor class + CLI demo |
| **13** | Human Validation Tool | Deferred | Future UI integration |
| **14** | Continuous Learning | Deferred | Monthly retraining pipeline |

---

## Phase 1 — Data Analysis Results

| Metric | Value |
| :--- | :--- |
| Total Articles | 367,073 |
| Unique MeSH Terms | 20,818 |
| Avg MeSH Terms / Article | 11.15 (min=1, max=34) |
| Major Topics | 1,328,552 (32.47%) |
| Minor Topics | 2,763,097 (67.53%) |
| Articles without Abstract | 0 |
| Articles without Title | 0 |
| Abstract Length (mean) | 1,686 chars |
| Abstract Length (median) | 1,675 chars |

---

## Phase 2 — Label Vocabulary

- **Top 500 labels** selected (sorted by frequency)
- Coverage: **74.8%** of all annotations (3,062,468 / 4,091,649)
- Most frequent: `D006801` (Humans) — 355,356 articles
- Least frequent in top 500: `D001291` (Attitude of Health Personnel) — 968 articles

---

## Phase 5 — Baseline Results

> [!IMPORTANT]
> The baseline validates dataset quality. Micro-F1 of **0.55** falls within the expected 0.45-0.65 range, confirming the dataset is well-formed for ML training.

| Metric | Validation | Test |
| :--- | :--- | :--- |
| **Micro-F1** | 0.5477 | **0.5502** |
| Macro-F1 | 0.0621 | 0.0627 |
| Micro-Precision | 0.8762 | 0.8764 |
| Micro-Recall | 0.3984 | 0.4009 |
| Precision@5 | 0.7326 | 0.7348 |
| Recall@5 | 0.4780 | 0.4789 |

> [!NOTE]
> Low Macro-F1 is expected because many of the 500 labels are rare. The transformer model with BCEWithLogitsLoss and attention mechanisms should significantly improve this.

---

## Next Steps: Running Transformer Training

```bash
# Install PyTorch and Transformers first:
pip install torch transformers accelerate

# Then run training:
cd mesh_predictor
python run_pipeline.py --train --top-k 500 --epochs 5 --batch-size 16
```

After training completes:

```bash
# Optimise classification threshold
python run_pipeline.py --threshold

# Run full evaluation on test set
python run_pipeline.py --evaluate
```

Incremental label expansion:

```bash
# Stage 2: Expand to 2000 labels
python build_vocabulary.py --top-k 2000
python run_pipeline.py --train --top-k 2000

# Stage 3: 5000 labels
python build_vocabulary.py --top-k 5000
python run_pipeline.py --train --top-k 5000
```

Interactive inference demo:

```bash
python inference.py
```
