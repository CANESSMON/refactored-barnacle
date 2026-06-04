"""
Central configuration for the MeSH Prediction Pipeline.
All paths, hyperparameters, and constants are defined here.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
WORKSPACE_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Create directories on import
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Load environment variables from workspace .env
load_dotenv(WORKSPACE_DIR / ".env")

# ── MongoDB ──────────────────────────────────────────────────────────────────
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = "model_training_dataset"
TRAINING_COLLECTION = "mesh_training_data"
DICTIONARY_COLLECTION = "mesh_dictionary"

# ── Artifact Paths ───────────────────────────────────────────────────────────
LABEL2ID_PATH = DATA_DIR / "label2id.json"
ID2LABEL_PATH = DATA_DIR / "id2label.json"
LABEL_FREQ_PATH = DATA_DIR / "label_frequencies.json"
SPLITS_PATH = DATA_DIR / "splits.json"
ANALYSIS_REPORT_PATH = REPORTS_DIR / "data_analysis_report.json"
BASELINE_REPORT_PATH = REPORTS_DIR / "baseline_report.json"
TRANSFORMER_REPORT_PATH = REPORTS_DIR / "transformer_report.json"
THRESHOLD_REPORT_PATH = REPORTS_DIR / "threshold_report.json"

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
MAX_SEQ_LENGTH = 512

# ── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 2
FP16 = True                       # Mixed precision training
MAX_GRAD_NORM = 1.0

# ── Label Strategy ───────────────────────────────────────────────────────────
# Start with top 500, then increase: 500 → 2000 → 5000 → full
TOP_K_LABELS = 500
MAJOR_TOPIC_WEIGHT = 2.0
MINOR_TOPIC_WEIGHT = 1.0

# ── Data Split ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
RANDOM_SEED = 42

# ── Inference ────────────────────────────────────────────────────────────────
DEFAULT_THRESHOLD = 0.5
TOP_K_PREDICTIONS = 10

# ── Baseline ─────────────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 50_000
TFIDF_NGRAM_RANGE = (1, 2)
BASELINE_MAX_ITER = 1000
