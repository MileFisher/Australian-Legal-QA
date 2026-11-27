"""Run real CPU/GPU inference and record exact prediction agreement separately.

This does not rescore answers or alter any historical evaluation artifact.
"""

import argparse
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, GENERATION_KWARGS, ROOT
from inference import LegalQA
import pandas as pd
import torch


def notebook_batch_check(engine, saved):
    """Diagnostic: reproduce the notebook's first batch of eight, without tuning."""
    rows = saved.iloc[:8]
    records = []
    for system in ("M1", "M2", "M3"):
        sequences = [engine._prepare(question, system)[0] for question in rows.question]
        examples = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in sequences]
        batch = engine.tokenizer.pad(examples, padding=True, return_tensors="pt").to(engine.device)
        model = engine.m3_model if system == "M3" else engine.models[system]
        with torch.inference_mode():
            outputs = model.generate(**batch, **GENERATION_KWARGS)
        predictions = engine.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for (_, row), prediction in zip(rows.iterrows(), predictions):
            original = row[f"{system}_prediction"]
            records.append({"test_id": int(row.test_id), "system": system,
                            "saved_prediction": original, "live_prediction": prediction,
                            "exact_agreement": prediction == original})
        print(f"Notebook batch diagnostic {system}: {sum(r['exact_agreement'] for r in records if r['system'] == system)}/8 match", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--test-ids", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/live_validation.json")
    parser.add_argument("--notebook-batch-check", action="store_true", help="Also compare the original first batch of eight")
    args = parser.parse_args()
    engine = LegalQA(device=args.device)
    saved = pd.read_csv(DATA_DIR / "test_predictions.csv").fillna("")
    records = []
    for test_id in args.test_ids:
        row = saved.loc[saved.test_id == test_id].iloc[0]
        for answer in engine.compare(row.question):
            original = row[f"{answer.system}_prediction"]
            record = {"test_id": test_id, "question": row.question,
                      "system": answer.system, "saved_prediction": original,
                      "live_prediction": answer.text, "exact_agreement": answer.text == original,
                      "seconds": answer.seconds, "input_tokens": answer.input_tokens}
            records.append(record)
            print(f"Test {test_id} {answer.system}: exact agreement={record['exact_agreement']}; {answer.seconds:.2f}s", flush=True)
    custom = []
    for question in ["What factors may a court consider when granting an extension of time?",
                     "Can a court order a party to pay legal costs?"]:
        answers = engine.compare(question)
        custom.append({"question": question, "answers": [asdict(answer) for answer in answers]})
        print(f"Custom question generated with all three models: {question}", flush=True)
    errors = {}
    for label, question in [("empty", "  "), ("long", "appeal " * 600)]:
        try:
            engine.compare(question)
        except ValueError as error:
            errors[label] = str(error)
        else:
            raise AssertionError(f"{label} input should have been rejected")
    report = {"device": str(engine.device), "python": platform.python_version(),
              "versions": {package: importlib.metadata.version(package) for package in
                           ["torch", "transformers", "tokenizers", "gradio", "numpy"]},
              "test_predictions": records, "custom_questions": custom, "input_errors": errors,
              "exact_matches": sum(record["exact_agreement"] for record in records),
              "comparisons": len(records), "m3_reuses_m2": engine.m3_model is engine.models["M2"]}
    if args.notebook_batch_check:
        report["notebook_batch_check"] = notebook_batch_check(engine, saved)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {args.output}\nExact prediction agreement: {report['exact_matches']}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
