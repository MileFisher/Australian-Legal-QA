"""Regression tests against saved retrieval logs and the original notebook code."""

import ast
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pytest

from config import DATA_DIR, MAX_INPUT_LENGTH, ROOT
from retrieval import BM25, build_rag_input, terms


def notebook_definitions(cell, names, namespace):
    notebook = json.loads((ROOT / "notebooks/04-m3-rag-and-evaluation.ipynb").read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][cell]["source"]))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(tree, "notebook04", "exec"), namespace)
    return namespace


def test_corpus_counts_and_order(retriever):
    assert len(retriever.corpus) == 1696
    assert retriever.corpus.document_id.nunique() == 1690
    original = pd.read_csv(DATA_DIR / "indexed_corpus.csv")
    assert retriever.corpus.passage_id.tolist() == original.passage_id.tolist()


def test_stable_ties_and_repeated_query_words():
    index = BM25(["appeal court", "appeal court", "costs"])
    assert [i for i, _ in index.search("unknown")] == [0, 1, 2]
    assert [i for i, _ in index.search("appeal")] == [0, 1, 2]
    assert index.search("appeal appeal") == index.search("appeal")
    assert terms("NSW's case_12 — café") == ["nsw", "s", "case_12", "café"]


def test_original_notebook_bm25(retriever):
    namespace = notebook_definitions(6, {"terms", "BM25"}, dict(
        re=re, math=math, np=np, Counter=Counter, defaultdict=defaultdict,
    ))
    original = namespace["BM25"]((retriever.corpus.citation + " " + retriever.corpus.source_text).tolist())
    for query in ["court appeal damages", "no_matching_term_xyz", "costs costs judgment"]:
        assert retriever.index.search(query) == original.search(query)


def test_all_saved_rankings_scores_and_passage_allocations(retriever, tokenizer):
    saved = pd.read_csv(DATA_DIR / "retrieved_passages.csv").fillna("")
    for _, group in saved.groupby("test_id", sort=False):
        group = group.sort_values("rank")
        question = group.iloc[0].question
        hits = retriever.retrieve(question)
        assert [row.passage_id for row, _ in hits] == group.passage_id.tolist()
        assert [score for _, score in hits] == pytest.approx(group.bm25_score.tolist(), abs=1e-10)
        ids, evidence = build_rag_input(question, hits, tokenizer)
        assert len(ids) <= 512 and ids[-1] == tokenizer.eos_token_id
        for actual, expected in zip(evidence, group.to_dict("records")):
            for key in ["rank", "passage_id", "document_id", "used_text", "full_source_text",
                        "used_tokens", "full_tokens", "truncated"]:
                assert actual[key] == expected[key], (group.iloc[0].test_id, key)


def test_original_notebook_prompt_token_ids(retriever, tokenizer):
    namespace = notebook_definitions(8, {"encode", "build_rag_input"}, dict(
        tokenizer=tokenizer, MAX_INPUT_LENGTH=MAX_INPUT_LENGTH,
    ))
    questions = pd.read_csv(DATA_DIR / "test_predictions.csv").question.iloc[:5]
    for question in questions:
        hits = retriever.retrieve(question)
        assert build_rag_input(question, hits, tokenizer) == namespace["build_rag_input"](question, hits)


def test_round_robin_redistributes_short_passage(tokenizer):
    texts = ["law", "appeal " * 800, "court " * 800]
    hits = [(pd.Series(dict(source_text=text, passage_id=str(i), document_id=str(i),
                            citation="case", url="")), 1.0) for i, text in enumerate(texts)]
    ids, evidence = build_rag_input("Why?", hits, tokenizer)
    assert len(ids) == 512
    assert not evidence[0]["truncated"]
    assert evidence[1]["used_tokens"] - evidence[2]["used_tokens"] in (0, 1)
    assert evidence[1]["truncated"] and evidence[2]["truncated"]


def test_long_question_rejected_without_silently_changing_it(retriever, tokenizer):
    with pytest.raises(ValueError, match="too long"):
        build_rag_input("appeal " * 600, retriever.retrieve("appeal"), tokenizer)
