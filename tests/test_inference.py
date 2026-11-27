import concurrent.futures
from unittest.mock import Mock

import pytest
import torch

import inference
from config import GENERATION_KWARGS
from inference import LegalQA, ModelLoadingError, validate_question


@pytest.mark.parametrize("question", [None, "", " \n\t", 12])
def test_empty_input(question):
    with pytest.raises(ValueError, match="Enter a legal question"):
        validate_question(question)


def test_character_limit():
    with pytest.raises(ValueError, match="too long"):
        validate_question("a" * 10001)


def test_checkpoints_load_on_cpu_and_m3_reuses_m2(engine):
    assert engine.device.type == "cpu"
    assert engine.m3_model is engine.models["M2"]
    for model in engine.models.values():
        assert not model.training
        assert next(model.parameters()).device.type == "cpu"
        assert sum(p.numel() for p in model.parameters()) == 60506624


def test_generation_uses_models_and_original_configuration(engine, monkeypatch):
    output = torch.tensor([engine.tokenizer.encode("generated test response")])
    calls = []

    def generate(**kwargs):
        assert torch.is_inference_mode_enabled()
        calls.append(kwargs)
        return output

    m1 = Mock(side_effect=generate)
    m2 = Mock(side_effect=generate)
    monkeypatch.setattr(engine.models["M1"], "generate", m1)
    monkeypatch.setattr(engine.models["M2"], "generate", m2)
    results = engine.compare("What is an appeal?")
    assert m1.call_count == 1 and m2.call_count == 2
    assert [r.system for r in results] == ["M1", "M2", "M3"]
    assert all(r.text == "generated test response" for r in results)
    for call in calls:
        assert {key: call[key] for key in GENERATION_KWARGS} == GENERATION_KWARGS
        assert call["input_ids"].shape[1] <= 512
        assert call["attention_mask"].sum() == call["input_ids"].shape[1]
    assert engine.tokenizer.decode(calls[0]["input_ids"][0], skip_special_tokens=True) == "question: What is an appeal?"
    assert "context:" in engine.tokenizer.decode(calls[2]["input_ids"][0], skip_special_tokens=True)
    assert len(results[2].evidence) == 3


def test_long_comparison_fails_before_generation(engine, monkeypatch):
    generate = Mock()
    monkeypatch.setattr(engine.models["M1"], "generate", generate)
    with pytest.raises(ValueError, match="too long"):
        engine.compare("appeal " * 600)
    generate.assert_not_called()
    ids, _, warning = engine._prepare("appeal " * 600, "M1")
    assert len(ids) == 512 and "truncated" in warning


def test_missing_checkpoint_is_actionable(tmp_path):
    with pytest.raises(ModelLoadingError, match="prepare_artifacts.py"):
        LegalQA(device="cpu", model_dirs={"M1": tmp_path / "missing"})


def test_load_error_is_actionable(monkeypatch):
    monkeypatch.setattr(inference.AutoTokenizer, "from_pretrained", Mock(side_effect=OSError("invalid tokenizer")))
    with pytest.raises(ModelLoadingError, match="invalid tokenizer"):
        LegalQA(device="cpu")


def test_singleton_under_concurrent_requests(monkeypatch):
    marker = object()
    factory = Mock(return_value=marker)
    monkeypatch.setattr(inference, "_engine", None)
    monkeypatch.setattr(inference, "LegalQA", factory)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        engines = list(pool.map(lambda _: inference.get_engine(), range(8)))
    assert all(item is marker for item in engines)
    factory.assert_called_once()
