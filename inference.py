"""
Phase 12 — Inference Service
==============================
Load a trained model and predict MeSH terms for arbitrary articles.
"""
import torch
import numpy as np
from transformers import AutoTokenizer
from typing import List, Optional

import config
import utils
from train import MeSHClassifier


class MeSHPredictor:
    def __init__(self, model_dir: str = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if model_dir is None:
            dirs = sorted(config.MODELS_DIR.iterdir())
            if not dirs:
                raise FileNotFoundError("No model directories found.")
            model_dir = dirs[-1]
        else:
            from pathlib import Path
            model_dir = Path(model_dir)

        model_cfg = utils.load_json(model_dir / "model_config.json")
        self.num_labels = model_cfg["num_labels"]
        self.top_k_labels = model_cfg["top_k"]

        self.label2id = utils.load_label2id(top_k=self.top_k_labels)
        self.id2label = utils.load_id2label(top_k=self.top_k_labels)

        # Load mesh name lookup
        self.mesh_names = {}
        try:
            dict_coll = utils.get_dictionary_collection()
            for doc in dict_coll.find(
                {"mesh_id": {"$in": list(self.label2id.keys())}},
                {"mesh_id": 1, "prefLabel": 1},
            ):
                self.mesh_names[doc["mesh_id"]] = doc.get("prefLabel", "")
        except Exception:
            pass

        # Load threshold
        try:
            th_report = utils.load_json(config.THRESHOLD_REPORT_PATH)
            self.threshold = th_report.get("best_threshold", config.DEFAULT_THRESHOLD)
        except FileNotFoundError:
            self.threshold = config.DEFAULT_THRESHOLD

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer")
        self.model = MeSHClassifier(config.MODEL_NAME, self.num_labels)
        self.model.load_state_dict(
            torch.load(model_dir / "best_model.pt", map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded ({self.num_labels} labels, device={self.device})")

    def predict(self, title: str, abstract: str,
                top_k: int = config.TOP_K_PREDICTIONS,
                threshold: Optional[float] = None) -> List[dict]:
        if threshold is None:
            threshold = self.threshold

        text = f"{title}\n[SEP]\n{abstract}"
        encoding = self.tokenizer(
            text, max_length=config.MAX_SEQ_LENGTH,
            padding="max_length", truncation=True, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs["logits"]).cpu().numpy()[0]

        ranked = np.argsort(probs)[::-1]
        predictions = []
        for idx in ranked[:top_k]:
            score = float(probs[idx])
            if score < threshold:
                break
            mesh_id = self.id2label.get(str(idx), f"UNKNOWN_{idx}")
            mesh_name = self.mesh_names.get(mesh_id, mesh_id)
            predictions.append({"mesh_id": mesh_id, "mesh_name": mesh_name,
                                "confidence": round(score, 4)})
        return predictions

    def predict_batch(self, articles: List[dict], **kwargs) -> List[List[dict]]:
        return [self.predict(a.get("title",""), a.get("abstract",""), **kwargs)
                for a in articles]


def demo():
    predictor = MeSHPredictor()
    print("\n" + "="*60 + "\n  MeSH Prediction Demo\n  Type 'quit' to exit.\n" + "="*60)
    while True:
        title = input("\nTitle: ").strip()
        if title.lower() == "quit": break
        abstract = input("Abstract: ").strip()
        if abstract.lower() == "quit": break
        for i, p in enumerate(predictor.predict(title, abstract), 1):
            print(f"  {i:2d}. {p['mesh_id']:<12} {p['mesh_name']:<40} {p['confidence']:.4f}")


if __name__ == "__main__":
    demo()
