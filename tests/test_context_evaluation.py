import json
import re
import unicodedata
from collections import Counter

import pandas as pd
import pytest

from config import DATA_DIR
from context_strategies import validation_grid
from corpus import file_hash
from evaluation import answer_scores, load_report, paired_comparison, select_configurations, verified_splits
from tests.test_retrieval import notebook_definitions


def test_metrics_match_notebook_and_every_saved_score():
    original = notebook_definitions(13, {"normalize", "fscore", "answer_scores"},
                                    dict(re=re, unicodedata=unicodedata, Counter=Counter))["answer_scores"]
    for _, row in pd.read_csv(DATA_DIR / "test_predictions.csv").fillna("").iterrows():
        for system in ("M1", "M2", "M3"):
            actual = answer_scores(row[f"{system}_prediction"], row.reference_answer)
            assert actual == original(row[f"{system}_prediction"], row.reference_answer)
            assert actual == pytest.approx([row[f"{system}_EM"], row[f"{system}_F1"], row[f"{system}_ROUGE_L"]])
    for p, r in [("", ""), ("the", ""), ("—‘’", ""), ("yes", "no"), ("word word", "word")]:
        assert answer_scores(p, r) == original(p, r)


def test_missing_and_modified_split_rejected(tmp_path):
    with pytest.raises(ValueError, match="Verified splits unavailable"):
        verified_splits(tmp_path)
    for name in ("train", "validation", "test"):
        (tmp_path / f"{name}.csv").write_text("question,answer\nchanged,data\n")
    with pytest.raises(ValueError, match="hashes differ"):
        verified_splits(tmp_path)


def test_paired_comparison_uses_question_ids_and_correct_units():
    rows = [dict(question_id=i, config_id=name, scores={"token_f1": score})
            for name, values in [("M3-A", [.1, .4, .5]), ("M3-B", [.3, .2, .5])] for i, score in enumerate(values)]
    result = paired_comparison(list(reversed(rows)), "M3-B")
    assert (result["improved"], result["worsened"], result["unchanged"]) == (1, 1, 1)
    assert result["mean_f1_difference"] == pytest.approx(0)
    assert result == paired_comparison(rows, "M3-B")
    with pytest.raises(ValueError, match="identical question IDs"):
        paired_comparison(rows[:-1], "M3-B")


def validation_report():
    return dict(status="complete", split="validation", question_count=146, question_ids=list(range(146)),
        configurations={name: c.to_dict() for name, c in validation_grid().items()},
        summaries=[dict(config_id=name, questions=146, exact_match=0, token_f1=float(i), rouge_l_f1=0)
                   for i, name in enumerate(validation_grid())])


def test_configuration_selection_is_validation_only():
    report = validation_report()
    selected, best = select_configurations(report)
    assert list(selected) == ["M3-A", "M3-B", "M3-C", "M3-D-80-15-5", "M3-E-250-50"]
    assert best == "M3-E-250-50"
    for key, value in [("split", "test"), ("status", "smoke"), ("question_count", 5)]:
        with pytest.raises(ValueError, match="complete 146-question"):
            select_configurations({**report, key: value})
    report["configurations"]["M3-E-250-50"]["chunk_tokens"] = 256
    with pytest.raises(ValueError, match="predeclared grid"):
        select_configurations(report)


def test_missing_corrupt_and_duplicate_artifacts_rejected(tmp_path):
    with pytest.raises(ValueError, match="not available"):
        load_report(tmp_path)
    records = [dict(question_id=0, config_id="M3-A")] * 2
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    report = dict(schema_version=1, status="smoke", question_ids=[0], question_count=1,
                  configurations={"M3-A": {}}, predictions_sha256=file_hash(path), summaries=[])
    (tmp_path / "plan.json").write_text(json.dumps({"question_ids": [0], "question_count": 1}))
    (tmp_path / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="duplicate"):
        load_report(tmp_path)
    path.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        load_report(tmp_path)


def test_cannot_label_a_partial_run_as_complete(tmp_path):
    report = dict(schema_version=1, status="complete", split="validation", question_ids=[0], question_count=146)
    (tmp_path / "plan.json").write_text(json.dumps({"question_ids": [0], "question_count": 146}))
    (tmp_path / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Question count"):
        load_report(tmp_path)
    report["question_count"] = 1
    (tmp_path / "plan.json").write_text(json.dumps({"question_ids": [0], "question_count": 1}))
    (tmp_path / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="every original split"):
        load_report(tmp_path)


def test_interrupted_artifact_publication_resumes_without_repeating_records(tmp_path, engine, monkeypatch):
    import torch
    from unittest.mock import Mock
    from scripts import evaluate_context_strategies as runner
    from context_strategies import ContextConfig
    generate = Mock(return_value=torch.tensor([engine.tokenizer.encode("Test answer")]))
    monkeypatch.setattr(engine.m3_model, "generate", generate)
    source = engine.retriever.corpus.iloc[0]
    frame = pd.DataFrame([dict(question="What is the case about?", answer="Test answer",
                               document_id=source.document_id, source_text=source.source_text)])
    destination = tmp_path / "experiment"
    def interrupted(*args):
        raise RuntimeError("Plot interrupted")
    monkeypatch.setattr(runner, "write_charts", interrupted)
    with pytest.raises(RuntimeError, match="Plot interrupted"):
        runner.run_experiment(engine, frame, "validation", {"M3-A": ContextConfig()}, destination, {}, limit=1)
    assert not (destination / "results.json").exists()
    assert len((destination / "predictions.jsonl").read_text().splitlines()) == 1
    monkeypatch.setattr(runner, "write_charts", lambda *args: None)
    runner.run_experiment(engine, frame, "validation", {"M3-A": ContextConfig()}, destination, {}, resume=True, limit=1)
    report, records = load_report(destination)
    assert len(records) == 1 and generate.call_count == 3  # two warm-ups, one evaluated generation
    report["summaries"][0]["token_f1"] = 0
    (destination / "results.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Summary metrics differ"):
        load_report(destination)
