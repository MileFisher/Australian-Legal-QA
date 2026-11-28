"""Run validation-selected M3 ablations without changing historical artifacts."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR
from context_strategies import validation_grid
from corpus import file_hash
from evaluation import (EXPERIMENT_DIR, SPLIT_DIR, METRICS, evaluate_answer, load_report,
                        paired_comparison, provenance, select_configurations, summarize, verified_splits)
from inference import LegalQA
from scripts.prepare_artifacts import prepare_artifacts


def write_charts(report, directory):
    frame = pd.DataFrame(report["summaries"]).set_index("config_id")
    plots = {
        "answer_quality": (frame[list(METRICS)], "Answer score (%)"),
        "token_allocation": (pd.DataFrame(frame.rank_tokens.tolist(), index=frame.index,
                                          columns=["Rank 1", "Rank 2", "Rank 3"]), "Mean supplied tokens"),
        "truncation": (frame[["gold_passage_truncation_rate", "included_passage_truncation_rate"]] * 100,
                       "Truncated among included passages (%)"),
        "latency": (pd.DataFrame(frame.latencies.tolist(), index=frame.index), "Mean time (seconds)"),
    }
    paired = pd.DataFrame(report["paired_comparisons"])
    if not paired.empty:
        plots["paired_changes"] = (paired.set_index("config_id")[["improved", "worsened", "unchanged"]], "Questions vs reproduced M3-A")
    for name, (data, ylabel) in plots.items():
        ax = data.plot.bar(figsize=(11, 5), rot=25)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{report['split'].title()} · {report['question_count']} questions · {report['status']}")
        plt.tight_layout()
        plt.savefig(Path(directory) / f"{name}.png", dpi=140)
        plt.close()


def case_packets(records, directory):
    saved = pd.read_csv(DATA_DIR / "test_predictions.csv").fillna("").set_index("test_id")
    packets = []
    for question_id in (54, 74, 84, 125, 143):
        alternatives = [r for r in records if r["question_id"] == question_id]
        if not alternatives:
            continue
        packets.append(dict(test_id=question_id, question=saved.loc[question_id, "question"],
            reference_answer=saved.loc[question_id, "reference_answer"],
            historical_m2_prediction=saved.loc[question_id, "M2_prediction"],
            historical_m3_prediction=saved.loc[question_id, "M3_prediction"],
            alternatives=alternatives, evidence_sufficiency="Requires review of the actual source spans; token overlap is not sufficiency."))
    (Path(directory) / "qualitative_cases.json").write_text(json.dumps(packets, ensure_ascii=False, indent=2), encoding="utf-8")


def run_experiment(engine, frame, split, configurations, directory, fingerprint, resume=False, limit=None):
    directory = Path(directory)
    if limit is not None:
        frame = frame.iloc[:limit]
    ids = list(map(int, frame.index))
    plan = dict(schema_version=1, split=split, question_ids=ids, question_count=len(frame),
                configurations={name: config.to_dict() for name, config in configurations.items()}, provenance=fingerprint)
    canonical = lambda value: json.dumps(value, sort_keys=True)
    if directory.exists():
        if not resume:
            raise ValueError(f"Output exists: {directory}. Use --resume or a new --output-root.")
        previous = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
        if canonical(previous) != canonical(plan):
            raise ValueError("Resume refused: input, configuration, code or environment changed.")
        if (directory / "results.json").exists():
            return load_report(directory)[0]
    else:
        directory.mkdir(parents=True)
        (directory / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    prediction_path = directory / "predictions.jsonl"
    records = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()] if prediction_path.exists() else []
    done = {(r["question_id"], r["config_id"]) for r in records}
    if len(done) != len(records) or not done.issubset({(i, name) for i in ids for name in configurations}):
        raise ValueError("Invalid partial experiment records.")
    # Same warm-up for all fresh/resumed runs; no warm-up output enters metrics.
    engine.answer_context("What factors may a court consider when granting an extension of time?")
    names = list(configurations)
    with prediction_path.open("a", encoding="utf-8", newline="\n") as stream:
        for position, (question_id, gold) in enumerate(frame.iterrows()):
            # Fixed candidate-pool diagnostics are independent of the configured
            # context depth; they are never supplied as labels to the generator.
            candidates = engine.retriever.retrieve(gold.question)
            order = names[position % len(names):] + names[:position % len(names)]
            for name in order:
                if (int(question_id), name) in done:
                    continue
                answer = engine.answer_context(gold.question, configurations[name], corpus="original")
                record = evaluate_answer(question_id, gold, answer, candidates, name)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
            if position % 5 == 0 or position + 1 == len(frame):
                print(f"{split}: {position + 1}/{len(frame)} questions, {len(records)} actual generations recorded", flush=True)
    report = {**plan, "status": "complete" if limit is None else "smoke",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "predictions_sha256": file_hash(prediction_path),
        "summaries": [summarize(records, name) for name in names],
        "paired_comparisons": [paired_comparison(records, name) for name in names if name != "M3-A"],
        "historical_baseline": pd.read_csv(DATA_DIR / "answer_metrics.csv").query("system == 'M3'").iloc[0].to_dict(),
        "notes": ["Historical baseline is the Kaggle test result and is not comparable to validation scores.",
                  "Hit@3 and MRR@3 describe the fixed top-three candidate pool; supplied-gold metrics describe actual model context.",
                  "Non-gold or lower-ranked passages are not automatically irrelevant or contradictory.",
                  "Gold truncation rate is conditional on supplying a gold passage; omitted passages are counted separately.",
                  "Paired differences and intervals use percentage points, paired with newly generated M3-A.",
                  "The test set has already been examined; overlap metrics do not establish legal correctness."]}
    write_charts(report, directory)
    if split == "test":
        case_packets(records, directory)
    # Publish completion only after all derived artifacts succeed. A failed run
    # can resume from its recorded generations without a false completion marker.
    temporary = directory / "results.json.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(directory / "results.json")
    print(pd.DataFrame(report["summaries"])[["config_id", *METRICS]].to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["smoke", "validation", "test", "all"], default="smoke")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--data-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=2, help="Smoke-only question count; full validation/test always use all rows")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    prepare_artifacts()
    frames = verified_splits(args.data_dir)
    engine = LegalQA(device=args.device)
    fingerprint = provenance(engine, args.data_dir)
    grid = validation_grid()
    if args.stage == "smoke":
        run_experiment(engine, frames["validation"], "validation", grid, args.output_root / "smoke", fingerprint, args.resume, args.limit)
        return
    if args.stage in ("validation", "all"):
        report = run_experiment(engine, frames["validation"], "validation", grid, args.output_root / "validation", fingerprint, args.resume)
    else:
        report = load_report(args.output_root / "validation")[0]
    if report["provenance"] != fingerprint:
        # JSON round trips turn tuples into lists only in configs, not provenance.
        raise ValueError("Validation provenance differs from the current test runtime or inputs.")
    selected, recommended = select_configurations(report)
    selection = dict(selected=list(selected), validation_recommendation=recommended,
                     criterion="Validation Token F1, then Exact Match, then ROUGE-L; ties use predeclared order.",
                     validation_report_sha256=file_hash(args.output_root / "validation/results.json"))
    (args.output_root / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print("Validation selection:", json.dumps(selection), flush=True)
    if args.stage in ("test", "all"):
        run_experiment(engine, frames["test"], "test", selected, args.output_root / "test", fingerprint, args.resume)


if __name__ == "__main__":
    main()
