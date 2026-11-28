"""Local-only model loading and real generation. No prediction files are read here."""

import os
import threading
import time
from dataclasses import dataclass, field

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from config import GENERATION_KWARGS, MAX_INPUT_LENGTH, MAX_QUESTION_CHARACTERS, MODEL_DIRS
from retrieval import LegalRetriever, ExpandedRetriever, build_rag_input
from context_strategies import ContextConfig, select_context


class ModelLoadingError(RuntimeError):
    """An actionable error that the UI can show without a traceback."""


def validate_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a legal question in English.")
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARACTERS:
        raise ValueError("Question is too long. Please enter fewer than 10,000 characters.")
    return question


@dataclass
class Answer:
    system: str
    text: str
    seconds: float
    input_tokens: int
    evidence: list = field(default_factory=list)
    warning: str = ""
    corpus: str = "original"
    strategy: str = "M3-A"
    context: object = None
    latencies: dict = field(default_factory=dict)
    peak_gpu_memory_bytes: int | None = None


class LegalQA:
    def __init__(self, device=None, model_dirs=None, corpus_path=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            # Small beam-search batches are often slower with many CPU threads.
            threads = int(os.environ.get("LEGAL_QA_THREADS", "4"))
            torch.set_num_threads(max(1, threads))
        self._lock = threading.Lock()
        self.models = {}
        self.tokenizers = {}
        try:
            for name, directory in (model_dirs or MODEL_DIRS).items():
                checkpoint = directory / "best_model"
                for filename in ("config.json", "model.safetensors", "tokenizer.json", "generation_config.json"):
                    if not (checkpoint / filename).is_file():
                        raise FileNotFoundError(checkpoint / filename)
                self.tokenizers[name] = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
                self.models[name] = T5ForConditionalGeneration.from_pretrained(
                    checkpoint, local_files_only=True, use_safetensors=True,
                ).to(self.device).eval()
            # Notebook 04 verifies identical tokenizers and uses M2's for all inputs.
            dirs = model_dirs or MODEL_DIRS
            if ((dirs["M1"] / "best_model/tokenizer.json").read_bytes()
                    != (dirs["M2"] / "best_model/tokenizer.json").read_bytes()):
                raise ValueError("M1 and M2 tokenizers differ from the verified experiment.")
            self.tokenizer = self.tokenizers["M2"]
            self.retriever = LegalRetriever(**({"corpus_path": corpus_path} if corpus_path else {}))
            self._retrievers = {"original": self.retriever}
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            raise ModelLoadingError(
                f"Could not load local artifacts: {error}. "
                "Run python scripts/prepare_artifacts.py and check requirements.txt. "
                "No replacement model will be downloaded."
            ) from error

    @property
    def m3_model(self):
        return self.models["M2"]

    def get_retriever(self, corpus):
        # Called within the engine's request lock; switching never reloads models.
        if corpus not in ("original", "expanded"):
            raise ValueError(f"Unknown corpus: {corpus}")
        if corpus not in self._retrievers:
            self._retrievers[corpus] = ExpandedRetriever()
        return self._retrievers[corpus]

    def _prepare(self, question, system, corpus="original"):
        if system == "M3":
            ids, evidence = build_rag_input(question, self.get_retriever(corpus).retrieve(question), self.tokenizer)
            return ids, evidence, ""
        if system not in ("M1", "M2"):
            raise ValueError(f"Unknown system: {system}")
        text = f"question: {question}"
        full_ids = self.tokenizer.encode(text, truncation=False)
        ids = self.tokenizer(text, max_length=MAX_INPUT_LENGTH, truncation=True)["input_ids"]
        warning = "Question-only input was truncated to 512 tokens." if len(full_ids) > MAX_INPUT_LENGTH else ""
        return ids, [], warning

    def _generate(self, model, ids):
        inputs = self.tokenizer.pad(
            [{"input_ids": ids, "attention_mask": [1] * len(ids)}],
            padding=True, return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            output = model.generate(**inputs, **GENERATION_KWARGS)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def _answer(self, question, system, corpus="original"):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        ids, evidence, warning = self._prepare(question, system, corpus)
        model = self.m3_model if system == "M3" else self.models[system]
        text = self._generate(model, ids)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return Answer(system, text, time.perf_counter() - start, len(ids), evidence, warning, corpus)

    def answer_context(self, question, config=None, corpus="original"):
        """Profile one M3 strategy using the same M2 instance and generation path."""
        question = validate_question(question)
        config = config or ContextConfig()
        with self._lock:
            retriever = self.get_retriever(corpus)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            start = time.perf_counter()
            hits = retriever.retrieve(question, k=config.top_k)
            retrieved = time.perf_counter()
            context = select_context(question, hits, self.tokenizer, config)
            constructed = time.perf_counter()
            text = self._generate(self.m3_model, context.input_ids)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            finished = time.perf_counter()
            latencies = dict(retrieval=retrieved - start, context=constructed - retrieved,
                             generation=finished - constructed, total=finished - start)
            peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None
            return Answer("M3", text, latencies["total"], len(context.input_ids), context.evidence,
                          context.warning, corpus, config.strategy, context, latencies, peak)

    def compare_contexts(self, question, configs, corpus="original"):
        return [self.answer_context(question, config, corpus) for config in configs]

    def answer(self, question, system="M3", corpus="original"):
        question = validate_question(question)
        with self._lock:
            self.get_retriever(corpus)
            return self._answer(question, system, corpus)

    def compare(self, question, corpus="original"):
        question = validate_question(question)
        with self._lock:
            # Reject an overlong RAG question before spending time on any model.
            self._prepare(question, "M3", corpus)
            return [self._answer(question, system, corpus) for system in ("M1", "M2", "M3")]


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    """One engine per process; concurrent first requests cannot double-load models."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = LegalQA(device=os.environ.get("LEGAL_QA_DEVICE") or None)
    return _engine
