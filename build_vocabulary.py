"""
Phase 2 — Label Vocabulary
============================
Build label2id.json and id2label.json from the training dataset.
Labels are sorted by descending frequency so that index 0 = most common term.
Supports top_k filtering for incremental label strategies.
"""
import json
from collections import Counter
from tqdm import tqdm

import config
import utils


def run(top_k: int = None):
    """
    Build vocabulary mappings.
    
    Args:
        top_k: If set, only include the top_k most frequent MeSH labels.
               Defaults to config.TOP_K_LABELS.
    """
    if top_k is None:
        top_k = config.TOP_K_LABELS

    coll = utils.get_training_collection()

    # ── Count label frequencies ──────────────────────────────────────────
    print("Counting MeSH term frequencies across all articles...")
    pipeline = [
        {"$unwind": "$mesh_terms"},
        {"$group": {
            "_id": "$mesh_terms.mesh_id",
            "name": {"$first": "$mesh_terms.mesh_name"},
            "count": {"$sum": 1},
        }},
        {"$sort": {"count": -1}},
    ]

    all_terms = list(coll.aggregate(pipeline, allowDiskUse=True))
    print(f"Total unique MeSH terms found: {len(all_terms):,}")

    # ── Save full frequency list ─────────────────────────────────────────
    freq_list = [
        {"mesh_id": t["_id"], "mesh_name": t["name"], "count": t["count"]}
        for t in all_terms
    ]
    utils.save_json(freq_list, config.LABEL_FREQ_PATH)

    # ── Build top_k vocabulary ───────────────────────────────────────────
    selected = all_terms[:top_k]
    print(f"\nBuilding vocabulary with top {top_k} labels...")
    print(f"  Most frequent:  {selected[0]['_id']} ({selected[0]['name']}) — {selected[0]['count']:,} articles")
    print(f"  Least frequent: {selected[-1]['_id']} ({selected[-1]['name']}) — {selected[-1]['count']:,} articles")

    label2id = {}
    id2label = {}
    for idx, term in enumerate(selected):
        mesh_id = term["_id"]
        label2id[mesh_id] = idx
        id2label[str(idx)] = mesh_id

    utils.save_json(label2id, config.LABEL2ID_PATH)
    utils.save_json(id2label, config.ID2LABEL_PATH)

    print(f"\n[OK] label2id.json  ({len(label2id)} entries) -> {config.LABEL2ID_PATH}")
    print(f"[OK] id2label.json  ({len(id2label)} entries) -> {config.ID2LABEL_PATH}")

    # ── Coverage statistics ──────────────────────────────────────────────
    total_annotations = sum(t["count"] for t in all_terms)
    covered_annotations = sum(t["count"] for t in selected)
    coverage_pct = 100 * covered_annotations / total_annotations if total_annotations else 0
    print(f"\nLabel coverage: {covered_annotations:,} / {total_annotations:,} annotations ({coverage_pct:.1f}%)")

    return label2id, id2label


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build MeSH label vocabulary")
    parser.add_argument("--top-k", type=int, default=None,
                        help=f"Number of top labels to include (default: {config.TOP_K_LABELS})")
    args = parser.parse_args()
    run(top_k=args.top_k)
