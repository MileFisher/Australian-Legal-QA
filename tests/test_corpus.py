import json
from unittest.mock import Mock

import pytest
import torch

from config import DATA_DIR, EXPANDED_DIR
from corpus import chunk_document, file_hash, verify_expanded, build_expanded
from retrieval import ExpandedRetriever


def test_chunks_preserve_source_spans_and_final_paragraph(tokenizer):
    text = "Section 1\n" + "A tenant may request repairs. " * 200 + "\nSection 2\nFinal unique provision."
    chunks = list(chunk_document(text, tokenizer, size=150, overlap=20))
    covered = set()
    for start, end, value in chunks:
        assert value == text[start:end]
        assert len(tokenizer.encode(value, add_special_tokens=False)) <= 150
        covered.update(range(start, end))
    assert all(i in covered for i, char in enumerate(text) if not char.isspace())
    assert "Final unique provision." in chunks[-1][2]
    assert len(chunks) > 1


def test_invalid_chunk_configuration(tokenizer):
    with pytest.raises(ValueError):
        list(chunk_document("Text", tokenizer, size=20, overlap=20))


def test_source_manifest_cannot_omit_document_hash(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {}}))
    (tmp_path / "documents.jsonl").write_text("unverified")
    with pytest.raises(ValueError, match="checksum for documents"):
        build_expanded(tmp_path, tmp_path / "output")


def test_docx_paragraph_spacing_and_size_limit(monkeypatch):
    import io
    import zipfile
    from scripts.prepare_expanded_corpus import docx_text
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:pStyle w:val="TOC5"/></w:pPr><w:r><w:t>62 Hours 165</w:t></w:r></w:p><w:p><w:r><w:t>62</w:t><w:tab/><w:t>Hours</w:t></w:r></w:p><w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p></w:body></w:document>')
    assert docx_text(raw.getvalue()) == "62\tHours\nSecond paragraph"
    monkeypatch.setattr(zipfile.ZipFile, "getinfo", lambda *args: type("Large", (), {"file_size": 65 * 1024 * 1024})())
    with pytest.raises(ValueError, match="uncompressed limit"):
        docx_text(raw.getvalue())


def test_missing_and_tampered_expansion(tmp_path):
    with pytest.raises(ValueError, match="Expanded corpus unavailable"):
        verify_expanded(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"schema_version": 1, "corpus_sha256": "wrong",
         "baseline_sha256": "wrong", "tokenizer_sha256": "wrong"}))
    (tmp_path / "indexed_corpus.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        verify_expanded(tmp_path)


def test_expanded_snapshot_preserves_original_rows(retriever):
    if not (EXPANDED_DIR / "manifest.json").exists():
        pytest.skip("Prepare the optional expanded snapshot to run its integration check.")
    expanded = ExpandedRetriever()
    baseline = expanded.corpus.iloc[:len(retriever.corpus)][retriever.corpus.columns]
    assert baseline.equals(retriever.corpus)
    assert expanded.manifest["baseline_sha256"] == file_hash(DATA_DIR / "indexed_corpus.csv")
    assert expanded.corpus.document_type.eq("primary_legislation").any()
    assert len(expanded.corpus) > len(retriever.corpus)


def test_mode_switch_reuses_models_and_keeps_original_default(engine, monkeypatch):
    original_model = engine.models["M2"]
    alternate = Mock()
    alternate.retrieve.return_value = engine.retriever.retrieve("appeal")
    monkeypatch.setitem(engine._retrievers, "expanded", alternate)
    generated = torch.tensor([engine.tokenizer.encode("Test answer")])
    monkeypatch.setattr(original_model, "generate", Mock(return_value=generated))
    result = engine.answer("What is an appeal?", corpus="expanded")
    assert result.corpus == "expanded"
    alternate.retrieve.assert_called_once()
    assert engine.m3_model is original_model
    assert engine.answer("What is an appeal?").corpus == "original"
    with pytest.raises(ValueError, match="Unknown corpus"):
        engine.answer("Question", corpus="unrecognised")
