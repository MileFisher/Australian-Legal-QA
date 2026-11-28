"""Versioned, local corpus construction. Source documents remain separate from QA."""

import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd

from config import DATA_DIR, EXPANDED_DIR, MODEL_DIRS


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk_document(text, tokenizer, size=150, overlap=20):
    """Yield verbatim source spans, preferring line boundaries near the token limit.

    Offsets refer to the preserved source text, not a decoded approximation. A long
    paragraph is split without discarding its tail. Overlap keeps boundary context.
    """
    if not 0 <= overlap < size or size < 16:
        raise ValueError("Require chunk size >= 16 and 0 <= overlap < size.")
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        if end < len(offsets):
            for candidate in range(end, start + max(overlap + 1, size // 2), -1):
                if "\n" in text[offsets[candidate - 1][1]:offsets[candidate][0]]:
                    end = candidate
                    break
        left, right = offsets[start][0], offsets[end - 1][1]
        # Tokenization at a new boundary can add a token; enforce the real count.
        while end > start + 1 and len(tokenizer.encode(text[left:right], add_special_tokens=False)) > size:
            end -= 1
            right = offsets[end - 1][1]
        value = text[left:right]
        if value.strip():
            yield left, right, value
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)


def build_expanded(source_dir, output_dir=EXPANDED_DIR, size=150, overlap=20):
    from transformers import AutoTokenizer

    source_dir, output_dir = Path(source_dir), Path(output_dir)
    source_manifest = json.loads((source_dir / "manifest.json").read_text(encoding="utf-8"))
    if "documents.jsonl" not in source_manifest.get("files", {}):
        raise ValueError("Source manifest must include a checksum for documents.jsonl.")
    for name, digest in source_manifest["files"].items():
        if Path(name).name != name or file_hash(source_dir / name) != digest:
            raise ValueError(f"Source snapshot integrity failure: {name}")
    if output_dir.exists():
        raise ValueError(f"Output already exists: {output_dir}. Choose a new output directory; existing corpora are never overwritten.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIRS["M2"] / "best_model", local_files_only=True)
    original = pd.read_csv(DATA_DIR / "indexed_corpus.csv").fillna("")
    rows = original.to_dict("records")
    for row in rows:
        row.update(origin="original", source_version="original experiment", document_date="",
                   source_name="Original QA excerpts", location="Original source excerpt")
    seen = {(r["document_id"], " ".join(r["source_text"].split())) for r in rows}
    documents = [json.loads(line) for line in (source_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    for doc in documents:
        for left, right, text in chunk_document(doc["text"], tokenizer, size, overlap):
            key = (doc["document_id"], " ".join(text.split()))
            if key in seen:
                continue
            seen.add(key)
            identity = f"{doc['document_id']}:{left}:{right}"
            rows.append({
                **{key: doc[key] for key in ("document_id", "citation", "jurisdiction", "document_type", "url",
                                             "source_version", "document_date", "source_name")},
                "passage_id": "expanded_" + hashlib.sha256(identity.encode()).hexdigest()[:24],
                "source_text": text, "origin": "expanded", "char_start": left, "char_end": right,
                "location": f"Source paragraphs {doc['text'][:left].count(chr(10)) + 1}-{doc['text'][:right].count(chr(10)) + 1}",
            })
            if len(rows) > 50000:
                raise ValueError("Pilot corpus exceeds the 50,000-passage limit. Use a smaller source snapshot.")
    frame = pd.DataFrame(rows).fillna("")
    if len(frame) == len(original):
        raise ValueError("Source snapshot produced no additional passages.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".corpus-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "corpus"
        staging.mkdir()
        frame.to_csv(staging / "indexed_corpus.csv", index=False)
        manifest = {
            "schema_version": 1, "name": "Expanded coverage pilot", "created_at": source_manifest["downloaded_at"],
            "passages": len(frame), "documents": int(frame.document_id.nunique()),
            "added_passages": len(frame) - len(original), "source_documents": len(documents),
            "chunk_tokens": size, "overlap_tokens": overlap,
            "corpus_sha256": file_hash(staging / "indexed_corpus.csv"),
            "baseline_sha256": file_hash(DATA_DIR / "indexed_corpus.csv"),
            "tokenizer_sha256": file_hash(MODEL_DIRS["M2"] / "best_model/tokenizer.json"),
            "source_manifest": source_manifest,
            "coverage": frame.groupby(["jurisdiction", "document_type"]).size().rename("passages").reset_index().to_dict("records"),
            "limitations": ["Bounded pilot, not comprehensive or guaranteed current law",
                            "Original QA excerpts are retained unchanged", "No answer-quality evaluation for expanded mode",
                            "Dataset viewer supplies only a partial export; source revision is checked",
                            "Paragraph numbers are extraction locations, not official judgment paragraph numbers"],
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(output_dir)
    return manifest


def verify_expanded(directory=EXPANDED_DIR):
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        expected = [(directory / "indexed_corpus.csv", manifest["corpus_sha256"]),
                    (DATA_DIR / "indexed_corpus.csv", manifest["baseline_sha256"]),
                    (MODEL_DIRS["M2"] / "best_model/tokenizer.json", manifest["tokenizer_sha256"])]
        if manifest["schema_version"] != 1 or any(file_hash(path) != digest for path, digest in expected):
            raise ValueError("Expanded corpus, baseline or tokenizer checksum differs from the manifest.")
        return manifest
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"Expanded corpus unavailable: {error}. Run scripts/prepare_expanded_corpus.py.") from error
