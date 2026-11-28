"""Render verified measurements and complete case evidence as readable Markdown."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR
from evaluation import EXPERIMENT_DIR, load_report, select_configurations
import pandas as pd


def table(rows, columns):
    def cell(value):
        if value is None:
            return "Not measured"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |"] +
        ["| " + " | ".join(cell(row[key]) for key, _ in columns) + " |" for row in rows])


def text_block(text):
    return "````text\n" + str(text) + "\n````\n"


def render(root=EXPERIMENT_DIR, case_ids=(12, 14, 54, 74, 84, 125, 143)):
    root = Path(root)
    validation, _ = load_report(root / "validation")
    test, records = load_report(root / "test")
    selected, recommendation = select_configurations(validation)
    if (test["status"] != "complete" or test["split"] != "test" or test["question_count"] != 147
            or set(test["configurations"]) != set(selected) or test["provenance"] != validation["provenance"]):
        raise ValueError("A matching full test run of the validation-selected configurations is required.")
    if any(test["configurations"][name] != validation["configurations"][name] for name in selected):
        raise ValueError("Test configuration parameters differ from validation selection.")
    if not case_ids or len(set(case_ids)) != len(case_ids) or any(i not in test["question_ids"] for i in case_ids):
        raise ValueError("Case IDs must be distinct evaluated test question IDs (0-146).")
    quality_columns = [("config_id", "Configuration"), ("exact_match", "EM (%)"),
                       ("token_f1", "Token F1 (%)"), ("rouge_l_f1", "ROUGE-L (%)")]
    original_metrics = pd.read_csv(DATA_DIR / "answer_metrics.csv").query("system == 'M3'").iloc[0].to_dict()
    historical = {"config_id": "Historical Kaggle M3", **original_metrics}
    sections = ["# M3 context-selection measurements",
        "These tables are rendered from verified, completed reports. The original corpus, checkpoint, tokenizer and decoding settings are fixed.",
        "## Validation (146 questions)", table(validation["summaries"], quality_columns),
        f"Validation selection: **{recommendation}**. Selection maximizes Token F1, then Exact Match and ROUGE-L; remaining ties follow the predeclared grid order. No test score is used to choose these configurations.",
        "## Test (147 previously examined questions)", table([historical] + test["summaries"], quality_columns),
        "M3-A is the newly reproduced baseline. Historical Kaggle scores are separate; paired comparisons below use reproduced M3-A.",
        "## Retrieval and supplied evidence",
        table(test["summaries"], [("config_id", "Configuration"), ("document_hit_at_1", "Document Hit@1"),
              ("document_hit_at_3", "Document Hit@3"), ("gold_passage_hit_at_1", "Gold Hit@1"),
              ("gold_passage_hit_at_3", "Gold Hit@3"), ("gold_passage_mrr_at_3", "Gold MRR@3"),
              ("supplied_gold_passage", "Supplied gold rate")]),
        "Retrieval scores describe the fixed top-three diagnostic pool, even for Top-1. The supplied-gold rate measures actual context inclusion; neither verifies that a generated claim is supported.",
        "## Paired test changes",
        table([{**row, "ci": f"[{row['mean_f1_difference_ci95'][0]:.4f}, {row['mean_f1_difference_ci95'][1]:.4f}]"}
               for row in test["paired_comparisons"]], [("config_id", "Configuration"), ("improved", "Improved"),
               ("worsened", "Worsened"), ("unchanged", "Unchanged"), ("mean_f1_difference", "Mean F1 change (pp)"),
               ("median_f1_difference", "Median F1 change (pp)"), ("ci", "95% bootstrap CI (pp)")]),
        "Intervals use 2,000 paired bootstrap resamples (seed 42) and are descriptive, without a multiple-comparison correction.",
        "## Context and efficiency",
        table([{**row, "rank1": row["rank_tokens"][0], "rank2": row["rank_tokens"][1], "rank3": row["rank_tokens"][2],
                "seconds": row["latencies"]["total"]} for row in test["summaries"]],
              [("config_id", "Configuration"), ("input_tokens", "Mean input"), ("rank1", "Rank 1 tokens"),
               ("rank2", "Rank 2 tokens"), ("rank3", "Rank 3 tokens"), ("unused_tokens", "Unused tokens"),
               ("fully_included_gold_passages", "Full gold passages"), ("gold_passage_truncation_rate", "Gold truncation rate"),
               ("seconds", "Mean total seconds")]),
        table(test["summaries"], [("config_id", "Configuration"), ("available_context_tokens", "Mean available context"),
              ("included_passage_truncation_rate", "Included passage truncation rate"),
              ("omitted_passages", "Mean omitted passages"), ("non_gold_passages_included", "Mean non-gold included"),
              ("lower_ranked_passages_included", "Mean lower-ranked included")]),
        "Gold truncation is conditional on including the gold passage. Omission and non-gold counts are separate fields in results.json; non-gold does not mean irrelevant.",
        table([{**row["latencies"], "config_id": row["config_id"], "gpu": row["peak_gpu_memory_bytes"]}
               for row in test["summaries"]], [("config_id", "Configuration"), ("retrieval", "Retrieval (s)"),
               ("context", "Context (s)"), ("generation", "Generation (s)"), ("total", "Total (s)"),
               ("gpu", "Peak allocated GPU bytes")]),
        test["provenance"]["timing"],
        "## Provenance", text_block(json.dumps(test["provenance"], indent=2)),
        "## Interpretation limits",
        "Answer overlap scores are not evidence sufficiency or legal correctness. The test set was examined during development. CPU/GPU and library differences can affect outputs. Qualitative analysis must inspect actual supplied contexts and generated statements; no causal error labels are inferred automatically.",
        "See the PNG charts and qualitative_details.md in the test directory. Full token IDs and all per-question measurements are in predictions.jsonl."]
    (root / "comparison.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    saved = pd.read_csv(DATA_DIR / "test_predictions.csv").fillna("").set_index("test_id")
    cases = ["# Qualitative evidence packet", "This packet preserves actual questions, references, predictions and model inputs. Interpretations are maintained separately after reviewing these records. The default cases include the five requested IDs, case 12 (later supporting span recovered) and case 14 (regression despite sufficient context)."]
    for question_id in case_ids:
        original = saved.loc[question_id]
        cases += [f"## Test {question_id}", "### Question", text_block(original.question),
                  "### Reference answer", text_block(original.reference_answer),
                  "### Historical M2 prediction", text_block(original.M2_prediction),
                  "### Historical Kaggle M3 prediction", text_block(original.M3_prediction)]
        for record in [r for r in records if r["question_id"] == question_id]:
            cases += [f"### {record['config_id']} · actual new inference", text_block(record["prediction"]),
                table([{**record["scores"], "tokens": record["input_tokens"], "seconds": record["latencies"]["total"]}],
                      [("exact_match", "EM (0–1)"), ("token_f1", "F1 (0–1)"), ("rouge_l_f1", "ROUGE-L (0–1)"),
                       ("tokens", "Input tokens"), ("seconds", "Seconds")]),
                table(record["evidence"], [("rank", "Rank"), ("citation", "Citation"), ("bm25_score", "BM25"),
                      ("used_tokens", "Used tokens"), ("full_tokens", "Full tokens"), ("included", "Included"), ("truncated", "Truncated")]),
                "Actual decoded input (EOS is counted but not printed):", text_block(record["prompt_text"]),
                "Selected positions (half-open source offsets):",
                table(record["segments"], [("context_order", "Order"), ("rank", "Rank"), ("token_start", "Token start"),
                      ("token_end", "Token end"), ("char_start", "Character start"), ("char_end", "Character end")])]
    (root / "test/qualitative_details.md").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    return root / "comparison.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=EXPERIMENT_DIR)
    parser.add_argument("--case-ids", type=int, nargs="+", default=[12, 14, 54, 74, 84, 125, 143])
    args = parser.parse_args()
    print(render(args.root, args.case_ids))
