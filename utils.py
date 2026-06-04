"""
Shared utilities for MongoDB access, label encoding/decoding, and I/O helpers.
"""
import json
import numpy as np
from pathlib import Path
from pymongo import MongoClient
from typing import Dict, List, Optional, Tuple

import config

# ── MongoDB ──────────────────────────────────────────────────────────────────

_client: Optional[MongoClient] = None


def get_mongo_client() -> MongoClient:
    """Return a singleton MongoDB client."""
    global _client
    if _client is None:
        _client = MongoClient(config.MONGODB_URI)
    return _client


def get_training_collection():
    """Return the mesh_training_data collection handle."""
    client = get_mongo_client()
    return client[config.DB_NAME][config.TRAINING_COLLECTION]


def get_dictionary_collection():
    """Return the mesh_dictionary collection handle."""
    client = get_mongo_client()
    return client[config.DB_NAME][config.DICTIONARY_COLLECTION]


# ── Label Vocabulary I/O ─────────────────────────────────────────────────────

def save_json(obj, path: Path):
    """Write a Python object to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {path}")


def load_json(path: Path):
    """Read a JSON file and return the parsed object."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_label2id(top_k: Optional[int] = None) -> Dict[str, int]:
    """
    Load label2id mapping.  If *top_k* is given, only return the first
    top_k entries (they are stored sorted by descending frequency).
    """
    mapping = load_json(config.LABEL2ID_PATH)
    if top_k is not None:
        mapping = {k: v for k, v in mapping.items() if v < top_k}
    return mapping


def load_id2label(top_k: Optional[int] = None) -> Dict[str, str]:
    """Load id2label mapping, optionally truncated to top_k."""
    mapping = load_json(config.ID2LABEL_PATH)
    if top_k is not None:
        mapping = {k: v for k, v in mapping.items() if int(k) < top_k}
    return mapping


# ── Label Encoding ───────────────────────────────────────────────────────────

def encode_labels(
    mesh_ids: List[str],
    label2id: Dict[str, int],
    num_labels: int,
) -> np.ndarray:
    """
    Convert a list of MeSH IDs into a multi-hot vector of length *num_labels*.
    IDs not present in label2id are silently skipped.
    """
    vec = np.zeros(num_labels, dtype=np.float32)
    for mid in mesh_ids:
        idx = label2id.get(mid)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def encode_labels_weighted(
    mesh_terms: List[dict],
    label2id: Dict[str, int],
    num_labels: int,
    major_weight: float = config.MAJOR_TOPIC_WEIGHT,
    minor_weight: float = config.MINOR_TOPIC_WEIGHT,
) -> np.ndarray:
    """
    Encode labels with Major/Minor weighting.
    Each mesh_term dict must have 'mesh_id' and 'is_major_topic'.
    Returns a weight vector (not binary).
    """
    vec = np.zeros(num_labels, dtype=np.float32)
    for term in mesh_terms:
        idx = label2id.get(term["mesh_id"])
        if idx is not None:
            weight = major_weight if term.get("is_major_topic") else minor_weight
            vec[idx] = weight
    return vec


def decode_predictions(
    probs: np.ndarray,
    id2label: Dict[str, str],
    threshold: float = config.DEFAULT_THRESHOLD,
    top_k: int = config.TOP_K_PREDICTIONS,
) -> List[dict]:
    """
    Decode a probability vector into a ranked list of predictions.
    Returns the top_k predictions above the threshold.
    """
    indices = np.argsort(probs)[::-1]
    results = []
    for idx in indices[:top_k]:
        score = float(probs[idx])
        if score < threshold:
            break
        mesh_id = id2label.get(str(idx), f"UNKNOWN_{idx}")
        results.append({
            "mesh_id": mesh_id,
            "confidence": round(score, 4),
        })
    return results


# ── Misc ─────────────────────────────────────────────────────────────────────

def load_splits() -> dict:
    """Load the train/val/test PMID splits."""
    return load_json(config.SPLITS_PATH)
