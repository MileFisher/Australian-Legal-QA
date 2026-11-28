"""Paths and the fixed settings from notebook 04 (no tuning in the demo)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_DIRS = {name: ROOT / "models" / name.lower() for name in ("M1", "M2")}
DATA_DIR = ROOT / "data" / "m3"
EXPANDED_DIR = ROOT / "data" / "expanded"
CORPUS_CHOICES = [("Original experiment", "original"), ("Expanded coverage (pilot)", "expanded")]
TOP_K = 3
BM25_K1 = 1.5
BM25_B = 0.75
MAX_INPUT_LENGTH = 512
MAX_NEW_TOKENS = 192
NUM_BEAMS = 4
GENERATION_KWARGS = dict(
    max_new_tokens=MAX_NEW_TOKENS,
    num_beams=NUM_BEAMS,
    early_stopping=True,
    do_sample=False,
)
EXPECTED_PASSAGES = 1696
EXPECTED_DOCUMENTS = 1690
MAX_QUESTION_CHARACTERS = 10000
