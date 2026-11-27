import app
import pytest
import zipfile


def test_empty_requests_clear_previous_answers_without_loading(monkeypatch):
    def unexpected_load():
        raise AssertionError("An empty question must not load models")
    monkeypatch.setattr(app, "get_engine", unexpected_load)
    assert app.generate_answer(" ")[:3] == ("", "", "")
    assert "Enter a legal question" in app.generate_answer("")[3]
    assert app.compare_models("")[:7] == ("",) * 7


def test_evidence_escapes_html_and_unsafe_urls():
    passage = dict(rank=1, citation="<script>alert(1)</script>", url="javascript:alert(1)",
                   bm25_score=1.0, passage_id="p1", used_tokens=1, full_tokens=2,
                   truncated=True, used_text="<img src=x>", full_source_text="<b>text</b>")
    result = app.evidence_html([passage])
    assert "<script>" not in result and "<img" not in result and "href=" not in result
    assert "&lt;script&gt;" in result and "Truncated: Yes" in result


def test_three_tab_interface_and_original_results():
    demo = app.build_app()
    tabs = [block["props"]["label"] for block in demo.config["components"] if block["type"] == "tabitem"]
    assert tabs == ["Legal Question Answering", "Model Comparison", "Experimental Results"]
    results = app.load_results()
    assert len(results["predictions"]) == 147
    assert len(results["cases"]) == 5
    assert results["checkpoints"]["M2"]["best_val_loss"] == 1.5489894437663971


@pytest.mark.parametrize("error", [FileNotFoundError("missing ZIP"), zipfile.BadZipFile("corrupt ZIP"), ValueError("changed checkpoint")])
def test_preparation_failures_are_visible_and_block_unverified_artifacts(monkeypatch, error):
    import scripts.prepare_artifacts
    def fail():
        raise error
    monkeypatch.setattr(scripts.prepare_artifacts, "prepare_artifacts", fail)
    status = app.prepare_startup()
    assert str(error) in status
    assert app.generate_answer("A valid question?", artifact_error=status) == ("", "", "", status)
    assert app.compare_models("A valid question?", artifact_error=status) == ("",) * 7 + (status,)
