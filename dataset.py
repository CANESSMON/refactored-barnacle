"""
Phase 4 — Dataset & Label Encoding
====================================
PyTorch Dataset that loads articles from MongoDB, tokenises text with
PubMedBERT, and encodes MeSH labels as multi-hot vectors.
Supports both binary and Major/Minor-weighted encoding.
"""
import numpy as np
from typing import Dict, List, Optional

import config
import utils


class MeSHDataset:
    """
    Lazy-loading PyTorch Dataset backed by MongoDB.
    Requires torch and transformers to be installed.

    Each __getitem__ call returns:
        input_ids      -- (max_seq_length,) int tensor
        attention_mask  -- (max_seq_length,) int tensor
        labels         -- (num_labels,)     float tensor  (multi-hot or weighted)
    """

    def __init__(
        self,
        pmids: List[str],
        label2id: Dict[str, int],
        tokenizer=None,
        max_length: int = config.MAX_SEQ_LENGTH,
        weighted: bool = False,
    ):
        """
        Args:
            pmids:     List of PMIDs for this split.
            label2id:  MeSH-ID → integer index mapping.
            tokenizer: HuggingFace tokenizer (created if None).
            max_length: Maximum token sequence length.
            weighted:  If True, use Major/Minor weighting instead of binary.
        """
        self.pmids = pmids
        self.label2id = label2id
        self.num_labels = len(label2id)
        self.max_length = max_length
        self.weighted = weighted

        # Pre-load all articles for this split into memory for speed
        print(f"Loading {len(pmids):,} articles from MongoDB...")
        coll = utils.get_training_collection()
        cursor = coll.find(
            {"pmid": {"$in": pmids}},
            {"pmid": 1, "text": 1, "mesh_terms": 1, "mesh_ids": 1},
        )
        self._data = {doc["pmid"]: doc for doc in cursor}
        # Reorder to match pmids list (filter out any missing)
        self.pmids = [p for p in pmids if p in self._data]
        print(f"Loaded {len(self.pmids):,} articles.")

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.pmids)

    def __getitem__(self, idx):
        doc = self._data[self.pmids[idx]]
        text = doc.get("text", "")

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        if self.weighted:
            labels = utils.encode_labels_weighted(
                doc.get("mesh_terms", []),
                self.label2id,
                self.num_labels,
            )
        else:
            labels = utils.encode_labels(
                doc.get("mesh_ids", []),
                self.label2id,
                self.num_labels,
            )

        import torch
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(labels, dtype=torch.float32),
        }


class MeSHTextDataset:
    """
    Lightweight dataset for the TF-IDF baseline.
    Loads all texts and labels into NumPy arrays.
    """

    def __init__(
        self,
        pmids: List[str],
        label2id: Dict[str, int],
    ):
        self.label2id = label2id
        self.num_labels = len(label2id)

        coll = utils.get_training_collection()
        cursor = coll.find(
            {"pmid": {"$in": pmids}},
            {"text": 1, "mesh_ids": 1},
        )

        self.texts = []
        self.labels = []
        for doc in cursor:
            self.texts.append(doc.get("text", ""))
            self.labels.append(
                utils.encode_labels(doc.get("mesh_ids", []), label2id, self.num_labels)
            )

        self.labels = np.array(self.labels)
        print(f"Loaded {len(self.texts):,} articles  |  label matrix shape: {self.labels.shape}")
