from unittest.mock import Mock

import torch
import pytest

import app
from context_strategies import validation_grid


def test_ui_configuration_matches_evaluated_weight_presets():
    assert app.make_context_config("M3-D", weights="70/20/10") == validation_grid()["M3-D-70-20-10"]
    assert app.make_context_config("M3-B").top_k == 1
    assert app.make_context_config("M3-A", top_k=2).top_k == 3


def test_live_callbacks_use_actual_selected_ids_and_show_zero_score_warning(engine, monkeypatch):
    generate = Mock(return_value=torch.tensor([engine.tokenizer.encode("A test output")]))
    monkeypatch.setattr(engine.m3_model, "generate", generate)
    monkeypatch.setattr(app, "get_engine", lambda: engine)
    monkeypatch.setattr(app, "load_results", Mock(side_effect=AssertionError("Live callback must not read historical answers")))
    result = app.generate_answer("zzqxvvqqq", strategy="M3-B")
    assert result[0] == "A test output"
    assert "scores are zero" in result[3]
    assert "Actual decoded model input" in result[2]
    assert "Context position 1" in result[2]
    assert "M3-B" in result[2]
    assert generate.call_count == 1
    assert generate.call_args.kwargs["input_ids"].shape[1] <= 512


def test_separate_context_comparison_always_generates_baseline(engine, monkeypatch):
    generate = Mock(return_value=torch.tensor([engine.tokenizer.encode("A test output")]))
    monkeypatch.setattr(engine.m3_model, "generate", generate)
    monkeypatch.setattr(app, "get_engine", lambda: engine)
    html, status = app.compare_context_answers("What is an appeal?", "original", ["M3-B", "M3-B"])
    assert "M3-A" in html and "M3-B" in html
    assert "Generated 2" in status and generate.call_count == 2
    assert app.compare_context_answers("", "original", ["M3-B"])[0] == ""
    assert generate.call_count == 2


def test_result_view_rejects_invalid_presentation_metadata(monkeypatch):
    import context_views
    report = dict(split="test", provenance={"timing": "Measured timing"})
    monkeypatch.setattr(context_views, "load_report", lambda _: (report, []))
    with pytest.raises(ValueError, match="Historical baseline"):
        context_views.load_view_report("unused", "test")
    report["historical_baseline"] = {"token_f1": 100}
    with pytest.raises(ValueError, match="Historical baseline"):
        context_views.load_view_report("unused", "test")
    with pytest.raises(ValueError, match="split"):
        context_views.load_view_report("unused", "validation")


def test_result_view_requires_matching_validation_selection():
    import copy
    from context_views import verify_test_selection
    from evaluation import select_configurations
    from tests.test_context_evaluation import validation_report

    validation = validation_report()
    validation["provenance"] = {"device": "cpu", "checkpoint_sha256": "original"}
    selected, _ = select_configurations(validation)
    test = dict(status="complete", provenance=copy.deepcopy(validation["provenance"]),
                configurations={name: config.to_dict() for name, config in selected.items()})
    verify_test_selection(validation, test)
    with pytest.raises(ValueError, match="matching validation"):
        verify_test_selection(None, test)
    imported = copy.deepcopy(test)
    imported["provenance"]["device"] = "cuda"
    with pytest.raises(ValueError, match="provenance or configurations"):
        verify_test_selection(validation, imported)
    imported = copy.deepcopy(test)
    imported["configurations"]["M3-C"]["top_k"] = 2
    with pytest.raises(ValueError, match="provenance or configurations"):
        verify_test_selection(validation, imported)
    imported = copy.deepcopy(test)
    del imported["configurations"]["M3-B"]
    with pytest.raises(ValueError, match="provenance or configurations"):
        verify_test_selection(validation, imported)
