import pytest
from transformers import AutoTokenizer

from config import MODEL_DIRS
from inference import LegalQA
from retrieval import LegalRetriever


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_DIRS["M2"] / "best_model", local_files_only=True)


@pytest.fixture(scope="session")
def retriever():
    return LegalRetriever()


@pytest.fixture(scope="session")
def engine():
    return LegalQA(device="cpu")
