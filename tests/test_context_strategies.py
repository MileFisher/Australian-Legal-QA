import json
from unittest.mock import Mock

import pandas as pd
import pytest
import torch

from config import DATA_DIR
from context_strategies import ContextConfig, select_context, validation_grid, weighted_allocation
from retrieval import BM25, build_rag_input
from tests.test_retrieval import notebook_definitions


def hits_for(texts, scores=None):
    return [(pd.Series(dict(source_text=text, passage_id=f"p{i}", document_id=f"d{i}",
                            citation=f"Case {i}", url=f"https://example.org/{i}")),
             (scores or [3, 2, 1])[i]) for i, text in enumerate(texts)]


def assert_display_matches_ids(result, tokenizer):
    prefix = tokenizer.encode(f"question: {QUESTION} context: ", add_special_tokens=False)
    separator = tokenizer.encode(" | ", add_special_tokens=False)
    context = []
    for i, segment in enumerate(result.segments):
        if i:
            context.extend(separator)
        context.extend(segment["token_ids"])
        source = result.evidence[segment["rank"] - 1]
        source_ids = tokenizer.encode(source["full_source_text"], add_special_tokens=False)
        assert segment["token_ids"] == source_ids[segment["token_start"]:segment["token_end"]]
        assert segment["used_text"] == tokenizer.decode(segment["token_ids"], skip_special_tokens=True)
    assert result.input_ids == prefix + context + [tokenizer.eos_token_id]
    assert result.context_text == tokenizer.decode(context, skip_special_tokens=True)
    assert result.prompt_text == tokenizer.decode(result.input_ids, skip_special_tokens=True)
    assert len(result.input_ids) <= 512
    assert result.unused_tokens == 512 - len(result.input_ids)


QUESTION = "What remedies are available for an injunction?"


def test_baseline_matches_all_original_notebook_prompts(retriever, tokenizer):
    original = notebook_definitions(8, {"encode", "build_rag_input"}, dict(tokenizer=tokenizer, MAX_INPUT_LENGTH=512))
    for question in pd.read_csv(DATA_DIR / "test_predictions.csv").question:
        hits = retriever.retrieve(question)
        actual = select_context(question, hits, tokenizer)
        ids, evidence = original["build_rag_input"](question, hits)
        assert actual.input_ids == ids
        for actual_row, expected_row in zip(actual.evidence, evidence):
            assert {key: actual_row[key] for key in expected_row} == expected_row


@pytest.mark.parametrize("config", list(validation_grid().values()))
def test_all_strategies_are_deterministic_bounded_and_display_actual_ids(tokenizer, config):
    hits = hits_for(["court costs " * 350, "appeal " * 250, "injunction remedy " * 200])
    first = select_context(QUESTION, hits, tokenizer, config)
    second = select_context(QUESTION, hits, tokenizer, config)
    assert first == second
    assert_display_matches_ids(first, tokenizer)


def test_top_one_and_rank_priority_skip_unused_passages(tokenizer):
    hits = hits_for(["injunction " * 900, "court " * 900, "appeal " * 900])
    top = select_context(QUESTION, hits, tokenizer, ContextConfig("M3-B", top_k=1))
    priority = select_context(QUESTION, hits, tokenizer, ContextConfig("M3-C"))
    assert top.input_ids == priority.input_ids
    assert len(top.input_ids) == 512
    assert [e["included"] for e in priority.evidence] == [True, False, False]
    assert len(priority.segments) == 1
    short = select_context(QUESTION, hits_for(["law", "appeal", "court"]), tokenizer, ContextConfig("M3-C"))
    assert all(not e["truncated"] for e in short.evidence)
    assert short.unused_tokens > 0


def test_weighted_allocation_and_redistribution(tokenizer):
    assert weighted_allocation([1000] * 3, 100, [.7, .2, .1]) == [70, 20, 10]
    allocated = weighted_allocation([5, 1000, 1000], 100, [.7, .2, .1])
    assert allocated == [5, 63, 32]
    assert weighted_allocation([1, 2, 3], 500, [.7, .2, .1]) == [1, 2, 3]
    result = select_context(QUESTION, hits_for(["law", "appeal " * 900, "court " * 900]), tokenizer, ContextConfig("M3-D"))
    assert result.unused_tokens == 0 and not result.evidence[0]["truncated"]
    assert result.evidence[1]["used_tokens"] > result.evidence[2]["used_tokens"]


def test_chunk_selection_recovers_later_text_and_removes_overlapping_tokens(tokenizer):
    text = "Routine history of litigation. " * 130 + "\nAn injunction provides remedies against ongoing unlawful conduct. " * 12
    result = select_context(QUESTION, hits_for([text, "unrelated " * 300, "unrelated " * 300]), tokenizer, ContextConfig("M3-E"))
    assert result.segments[0]["token_start"] > 0
    assert "injunction" in result.segments[0]["used_text"].lower()
    covered = {}
    for segment in result.segments:
        tokens = set(range(segment["token_start"], segment["token_end"]))
        prior = covered.setdefault(segment["rank"], set())
        assert not prior.intersection(tokens)
        prior.update(tokens)
    assert_display_matches_ids(result, tokenizer)


def test_reference_fields_do_not_affect_selection(tokenizer):
    hits = hits_for(["court " * 180, "injunction " * 180, "appeal " * 180])
    before = select_context(QUESTION, hits, tokenizer, ContextConfig("M3-E"))
    for row, _ in hits:
        row["answer"] = "secret reference answer"
        row["question"] = "a different question"
        row["gold_document_id"] = "leaked label"
    assert select_context(QUESTION, hits, tokenizer, ContextConfig("M3-E")) == before


def test_zero_scores_warn_without_changing_baseline(tokenizer):
    hits = hits_for(["court " * 100, "appeal " * 100, "costs " * 100], scores=[0, 0, 0])
    result = select_context(QUESTION, hits, tokenizer)
    assert "zero" in result.warning and "corpus order" in result.warning
    assert result.input_ids == build_rag_input(QUESTION, hits, tokenizer)[0]
    assert BM25(["court", "appeal", "costs"]).search("qzxv") == [(0, 0.0), (1, 0.0), (2, 0.0)]


@pytest.mark.parametrize("config", list(validation_grid().values()))
def test_empty_and_long_questions_rejected(tokenizer, config):
    hits = hits_for(["law", "appeal", "court"])
    with pytest.raises(ValueError, match="Enter"):
        select_context(" ", hits, tokenizer, config)
    with pytest.raises(ValueError, match="too long"):
        select_context("appeal " * 600, hits, tokenizer, config)


@pytest.mark.parametrize("kwargs", [{"strategy": "missing"}, {"top_k": 0}, {"strategy": "M3-B"},
    {"max_input_length": 1024}, {"weights": (float("nan"), 1, 1)}, {"overlap_tokens": 225}])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ContextConfig(**kwargs)


def test_context_strategies_share_m2_and_generation_arguments(engine, monkeypatch):
    generate = Mock(return_value=torch.tensor([engine.tokenizer.encode("test response")]))
    monkeypatch.setattr(engine.m3_model, "generate", generate)
    m1 = Mock()
    monkeypatch.setattr(engine.models["M1"], "generate", m1)
    model = engine.m3_model
    results = engine.compare_contexts(QUESTION, [ContextConfig(), ContextConfig("M3-B", top_k=1), ContextConfig("M3-E")])
    assert engine.m3_model is model and generate.call_count == 3
    m1.assert_not_called()
    for answer, call in zip(results, generate.call_args_list):
        assert call.kwargs["input_ids"][0].tolist() == answer.context.input_ids
        assert answer.seconds == answer.latencies["total"]
        assert answer.peak_gpu_memory_bytes is None
