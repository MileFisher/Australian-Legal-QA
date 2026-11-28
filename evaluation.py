"""Notebook-compatible metrics and independently verified context experiments."""

import importlib.metadata
import json
import platform
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import DATA_DIR, GENERATION_KWARGS, MODEL_DIRS, ROOT
from context_strategies import validation_grid
from corpus import file_hash

EXPERIMENT_DIR = ROOT / "experiments/m3_context_selection"
SPLIT_DIR = ROOT / "data/context_splits"
METRICS = ("exact_match", "token_f1", "rouge_l_f1")


def normalize(text):
    text = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in str(text).lower())
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def fscore(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def answer_scores(pred, ref):
    # Port of notebook 04 cell 13, including empty-string and Unicode behavior.
    p, r = normalize(pred), normalize(ref)
    pt, rt = p.split(), r.split()
    exact = float(p == r)
    if not pt or not rt:
        return exact, exact, exact
    overlap = sum((Counter(pt) & Counter(rt)).values())
    f1 = fscore(overlap / len(pt), overlap / len(rt))
    prev = [0] * (len(rt) + 1)
    for word in pt:
        cur = [0]
        for j, other in enumerate(rt, 1):
            cur.append(prev[j - 1] + 1 if word == other else max(cur[-1], prev[j]))
        prev = cur
    rouge = fscore(prev[-1] / len(pt), prev[-1] / len(rt))
    return exact, f1, rouge


def verified_splits(directory=SPLIT_DIR):
    directory = Path(directory)
    expected = json.loads((MODEL_DIRS["M2"] / "training_config.json").read_text())["split_sha256"]
    try:
        if {name: file_hash(directory / f"{name}.csv") for name in expected} != expected:
            raise ValueError("Split hashes differ from M2 training.")
        frames = {name: pd.read_csv(directory / f"{name}.csv").fillna("") for name in expected}
        if [len(frames[n]) for n in ("train", "validation", "test")] != [1175, 146, 147]:
            raise ValueError("Unexpected original split sizes.")
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            for key in ("question", "document_id", "citation"):
                if set(frames[a][key]) & set(frames[b][key]):
                    raise ValueError(f"Split overlap: {a}/{b}/{key}")
        saved = pd.read_csv(DATA_DIR / "test_predictions.csv").fillna("")
        if (frames["test"].question.tolist() != saved.question.tolist()
                or frames["test"].answer.tolist() != saved.reference_answer.tolist()):
            raise ValueError("Test order or reference answers differ from the original experiment.")
        return frames
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"Verified splits unavailable: {error}. Run scripts/prepare_context_data.py.") from error


def provenance(engine, split_directory=SPLIT_DIR):
    config = json.loads((DATA_DIR / "m3_config.json").read_text())
    corpus_hash = file_hash(DATA_DIR / "indexed_corpus.csv")
    if corpus_hash != config["corpus_sha256"]:
        raise ValueError("Original corpus differs from the saved experiment.")
    return dict(corpus_sha256=corpus_hash, corpus="original",
        checkpoint_sha256=file_hash(MODEL_DIRS["M2"] / "best_model/model.safetensors"),
        tokenizer_sha256=file_hash(MODEL_DIRS["M2"] / "best_model/tokenizer.json"),
        split_sha256={name: file_hash(Path(split_directory) / f"{name}.csv") for name in ("train", "validation", "test")},
        generation=GENERATION_KWARGS, bm25=dict(k1=1.5, b=0.75), max_input_length=512,
        device=str(engine.device), gpu=torch.cuda.get_device_name(engine.device) if engine.device.type == "cuda" else None,
        python=platform.python_version(), cpu_threads=torch.get_num_threads(), batch_size=1,
        versions={p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers", "numpy", "pandas")},
        code_sha256={p: file_hash(ROOT / p) for p in ("context_strategies.py", "evaluation.py", "inference.py", "retrieval.py",
            "scripts/evaluate_context_strategies.py", "scripts/prepare_context_data.py")},
        timing="Measured instrumented-pipeline latency: one warmed-up engine, per-question batch size 1; load/queue/evaluation excluded. Context timing includes source-offset bookkeeping; M3-A also calls the unchanged baseline builder. Generation includes padding, device transfer and decoding; CUDA synchronized; GPU peak is absolute allocated memory including loaded models.")


def evaluate_answer(question_id, gold, answer, candidate_hits, config_id):
    """Gold fields are inspected only after inference; never passed to selection."""
    def is_gold(row):
        return row["document_id"] == gold.document_id and row["source_text"] == gold.source_text
    doc_ranks = [i + 1 for i, (row, _) in enumerate(candidate_hits) if row.document_id == gold.document_id]
    gold_ranks = [i + 1 for i, (row, _) in enumerate(candidate_hits) if is_gold(row)]
    included = [e for e in answer.evidence if e["included"]]
    supplied_gold = [e for e in included if e["document_id"] == gold.document_id and e["full_source_text"] == gold.source_text]
    selected_gold = [e for e in answer.evidence if e["document_id"] == gold.document_id and e["full_source_text"] == gold.source_text]
    context = answer.context
    return dict(question_id=int(question_id), config_id=config_id, question=gold.question,
        reference_answer=gold.answer, gold_document_id=gold.document_id, gold_source_text=gold.source_text,
        prediction=answer.text, scores=dict(zip(METRICS, answer_scores(answer.text, gold.answer))),
        document_hit_at_1=int(1 in doc_ranks), document_hit_at_3=int(bool(doc_ranks)),
        gold_passage_hit_at_1=int(1 in gold_ranks), gold_passage_hit_at_3=int(bool(gold_ranks)),
        gold_passage_mrr_at_3=1 / min(gold_ranks) if gold_ranks else 0,
        retrieved_gold_passage=bool(selected_gold), supplied_gold_passage=bool(supplied_gold),
        gold_passage_truncated=any(e["truncated"] for e in supplied_gold) if supplied_gold else None,
        fully_included_gold_passage=any(not e["truncated"] for e in supplied_gold),
        included_passages=len(included), truncated_included_passages=sum(e["truncated"] for e in included),
        omitted_passages=len(answer.evidence) - len(included),
        non_gold_passages_included=len(included) - len(supplied_gold),
        lower_ranked_passages_included=sum(e["rank"] > 1 for e in included),
        input_tokens=answer.input_tokens, available_context_tokens=context.available_context_tokens,
        unused_tokens=context.unused_tokens, rank_tokens=[next((e["used_tokens"] for e in answer.evidence if e["rank"] == rank), 0) for rank in (1, 2, 3)],
        input_ids=context.input_ids, prompt_text=context.prompt_text, context_text=context.context_text,
        evidence=answer.evidence, segments=context.segments, warning=answer.warning,
        latencies=answer.latencies, peak_gpu_memory_bytes=answer.peak_gpu_memory_bytes,
        candidate_retrieval=[dict(rank=i + 1, passage_id=row.passage_id, document_id=row.document_id,
                                 citation=row.citation, bm25_score=score) for i, (row, score) in enumerate(candidate_hits)])


def summarize(records, config_id):
    rows = [r for r in records if r["config_id"] == config_id]
    if not rows:
        raise ValueError(f"No evaluated records for {config_id}.")
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    included = sum(r["included_passages"] for r in rows)
    gold_truncations = [r["gold_passage_truncated"] for r in rows if r["gold_passage_truncated"] is not None]
    return dict(config_id=config_id, questions=len(rows),
        **{metric: float(np.mean([r["scores"][metric] for r in rows])) * 100 for metric in METRICS},
        **{key: mean(key) for key in ("document_hit_at_1", "document_hit_at_3", "gold_passage_hit_at_1",
            "gold_passage_hit_at_3", "gold_passage_mrr_at_3", "input_tokens", "available_context_tokens", "unused_tokens",
            "non_gold_passages_included", "lower_ranked_passages_included", "omitted_passages", "supplied_gold_passage")},
        rank_tokens=np.mean([r["rank_tokens"] for r in rows], axis=0).tolist(),
        gold_passage_truncation_rate=float(np.mean(gold_truncations)) if gold_truncations else None,
        included_passage_truncation_rate=sum(r["truncated_included_passages"] for r in rows) / included if included else None,
        fully_included_gold_passages=sum(r["fully_included_gold_passage"] for r in rows),
        latencies={phase: float(np.mean([r["latencies"][phase] for r in rows])) for phase in ("retrieval", "context", "generation", "total")},
        peak_gpu_memory_bytes=max((r["peak_gpu_memory_bytes"] for r in rows if r["peak_gpu_memory_bytes"] is not None), default=None))


def paired_comparison(records, config_id, samples=2000):
    baseline = {r["question_id"]: r["scores"]["token_f1"] for r in records if r["config_id"] == "M3-A"}
    alternative = {r["question_id"]: r["scores"]["token_f1"] for r in records if r["config_id"] == config_id}
    if not baseline or baseline.keys() != alternative.keys():
        raise ValueError("Paired comparisons require identical question IDs and a reproduced M3-A baseline.")
    delta = np.array([alternative[i] - baseline[i] for i in sorted(baseline)]) * 100
    rng = np.random.default_rng(42)
    boot = delta[rng.integers(0, len(delta), size=(samples, len(delta)))].mean(axis=1)
    return dict(config_id=config_id, improved=int((delta > 1e-10).sum()), worsened=int((delta < -1e-10).sum()),
        unchanged=int((np.abs(delta) <= 1e-10).sum()), mean_f1_difference=float(delta.mean()),
        median_f1_difference=float(np.median(delta)), mean_f1_difference_ci95=np.quantile(boot, [.025, .975]).tolist(),
        bootstrap_samples=samples, bootstrap_seed=42, units="percentage points", comparison="reproduced M3-A")


def select_configurations(report):
    grid = validation_grid()
    if (report.get("status") != "complete" or report.get("split") != "validation"
            or report.get("question_count") != 146 or report.get("question_ids") != list(range(146))
            or set(report.get("configurations", {})) != set(grid)):
        raise ValueError("Selection requires a complete 146-question validation run of the predeclared grid.")
    canonical = lambda value: json.dumps(value, sort_keys=True)
    if any(canonical(report["configurations"][name]) != canonical(config.to_dict()) for name, config in grid.items()):
        raise ValueError("Validation configurations differ from the predeclared grid.")
    summaries = {row["config_id"]: row for row in report["summaries"]}
    if set(summaries) != set(grid) or any(row["questions"] != 146 for row in summaries.values()):
        raise ValueError("Incomplete validation summaries.")
    def best(names):
        return max(names, key=lambda name: tuple(summaries[name][metric] for metric in ("token_f1", "exact_match", "rouge_l_f1")))
    selected = ["M3-A"] + [best([name for name, config in grid.items() if config.strategy == family]) for family in ("M3-B", "M3-C", "M3-D", "M3-E")]
    return {name: grid[name] for name in selected}, best(list(grid))


def load_report(directory):
    """Reject missing, partial, corrupted or mismatched experiment artifacts."""
    directory = Path(directory)
    try:
        report = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        if report["schema_version"] != 1 or report["status"] not in ("complete", "smoke"):
            raise ValueError("Unsupported or incomplete experiment.")
        plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in plan.items()):
            raise ValueError("Result metadata differs from the recorded experiment plan.")
        ids = report["question_ids"]
        if len(set(ids)) != len(ids) or report["question_count"] != len(ids):
            raise ValueError("Question count does not match distinct question IDs.")
        if report["status"] == "complete" and ids != list(range({"validation": 146, "test": 147}[report["split"]])):
            raise ValueError("A complete experiment must contain every original split question.")
        predictions = directory / "predictions.jsonl"
        if file_hash(predictions) != report["predictions_sha256"]:
            raise ValueError("Prediction checksum mismatch.")
        records = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
        expected = {(i, name) for i in report["question_ids"] for name in report["configurations"]}
        actual = [(r["question_id"], r["config_id"]) for r in records]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError("Missing or duplicate question/configuration records.")
        for row in records:
            expected_scores = dict(zip(METRICS, answer_scores(row["prediction"], row["reference_answer"])))
            if row["scores"] != expected_scores:
                raise ValueError("Recorded answer scores differ from the actual prediction and reference.")
        expected_summaries = [summarize(records, name) for name in report["configurations"]]
        if report["summaries"] != expected_summaries:
            raise ValueError("Summary metrics differ from the recorded per-question results.")
        expected_paired = [paired_comparison(records, name) for name in report["configurations"] if name != "M3-A"]
        if report["paired_comparisons"] != expected_paired:
            raise ValueError("Paired comparisons differ from the recorded per-question results.")
        return report, records
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Experiment not available: {error}") from error
