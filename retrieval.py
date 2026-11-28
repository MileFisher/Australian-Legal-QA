"""Notebook 04's BM25 and token-budget algorithm, with explicit input errors."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    BM25_B, BM25_K1, DATA_DIR, EXPECTED_DOCUMENTS, EXPECTED_PASSAGES,
    MAX_INPUT_LENGTH, TOP_K, EXPANDED_DIR,
)


def terms(text):
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


class BM25:
    def __init__(self, texts, k1=BM25_K1, b=BM25_B):
        self.k1, self.b = k1, b
        docs = [terms(text) for text in texts]
        if not docs:
            raise ValueError("Cannot build BM25 with an empty corpus.")
        self.lengths = np.array([len(doc) for doc in docs], dtype=float)
        self.n = len(docs)
        self.avgdl = max(self.lengths.mean(), 1.0)
        self.postings = defaultdict(list)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))
        self.idf = {
            term: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def search(self, query, k=TOP_K):
        scores = np.zeros(self.n)
        # Preserve the notebook's set semantics: repeated query words count once.
        for term in set(terms(query)):
            for i, tf in self.postings.get(term, []):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order]


class LegalRetriever:
    def __init__(self, corpus_path: Path = DATA_DIR / "indexed_corpus.csv"):
        columns = ["passage_id", "document_id", "citation", "jurisdiction",
                   "document_type", "url", "source_text"]
        self.corpus = pd.read_csv(corpus_path, usecols=columns).fillna("").reset_index(drop=True)
        self._build_index(EXPECTED_PASSAGES, EXPECTED_DOCUMENTS)

    def _build_index(self, passages, documents):
        if len(self.corpus) != passages or self.corpus.document_id.nunique() != documents:
            raise ValueError(f"Expected {passages:,} passages and {documents:,} unique documents.")
        if not self.corpus.passage_id.is_unique or not self.corpus.source_text.str.strip().ne("").all():
            raise ValueError("Corpus contains duplicate passage IDs or empty passages.")
        # Do not sort, deduplicate, or index questions, answers, IDs or URLs.
        self.index = BM25((self.corpus.citation + " " + self.corpus.source_text).tolist())

    def retrieve(self, question, k=TOP_K):
        return [(self.corpus.iloc[i], score) for i, score in self.index.search(question, k=k)]


class ExpandedRetriever(LegalRetriever):
    def __init__(self, directory=EXPANDED_DIR):
        from corpus import verify_expanded
        self.manifest = verify_expanded(directory)
        self.corpus = pd.read_csv(Path(directory) / "indexed_corpus.csv").fillna("").reset_index(drop=True)
        self._build_index(self.manifest["passages"], self.manifest["documents"])


def build_rag_input(question, hits, tokenizer):
    """Return the actual model token IDs and a faithful per-passage audit trail."""
    if not hits:
        raise ValueError("No passages available.")
    prefix_ids = tokenizer.encode(f"question: {question} context: ", add_special_tokens=False)
    sep = tokenizer.encode(" | ", add_special_tokens=False)
    budget = MAX_INPUT_LENGTH - len(prefix_ids) - (len(hits) - 1) * len(sep) - 1
    if budget < len(hits):
        raise ValueError("Question is too long for the 512-token retrieval budget. Please shorten it.")
    chunks = [tokenizer.encode(str(row.source_text), add_special_tokens=False) for row, _ in hits]
    allocation = [0] * len(chunks)
    while budget > 0:
        progressed = False
        for i, chunk in enumerate(chunks):
            if allocation[i] < len(chunk) and budget > 0:
                allocation[i] += 1
                budget -= 1
                progressed = True
        if not progressed:
            break
    ids = list(prefix_ids)
    evidence = []
    for rank, ((row, score), chunk, n_tokens) in enumerate(zip(hits, chunks, allocation), start=1):
        if rank > 1:
            ids.extend(sep)
        used_ids = chunk[:n_tokens]
        ids.extend(used_ids)
        evidence.append({
            "rank": rank, "passage_id": row.passage_id, "document_id": row.document_id,
            "citation": row.citation, "url": row.url, "bm25_score": score,
            "full_source_text": row.source_text,
            "used_text": tokenizer.decode(used_ids, skip_special_tokens=True),
            "used_tokens": len(used_ids), "full_tokens": len(chunk),
            "truncated": len(used_ids) < len(chunk),
        })
        for key in ("origin", "source_version", "document_date", "source_name", "location"):
            if key in row:
                evidence[-1][key] = row[key]
    ids.append(tokenizer.eos_token_id)
    return ids, evidence
