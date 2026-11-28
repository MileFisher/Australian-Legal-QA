"""Read-only presentation of calculated context-selection experiment artifacts."""

import json

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR, ROOT
from evaluation import EXPERIMENT_DIR, METRICS, load_report, select_configurations


def comparison_plot(frame, title, ylabel):
    with plt.rc_context({"font.size": 9}):
        ax = frame.plot.bar(figsize=(9, 4), rot=25)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.figure.tight_layout()
        plt.close(ax.figure)
        return ax.figure


def load_view_report(directory, stage):
    report, records = load_report(directory)
    if report.get("split") != stage or not isinstance(report.get("provenance", {}).get("timing"), str):
        raise ValueError("Experiment split or presentation metadata is invalid.")
    historical = pd.read_csv(DATA_DIR / "answer_metrics.csv").query("system == 'M3'").iloc[0].to_dict()
    if report.get("historical_baseline") != historical:
        raise ValueError("Historical baseline metadata differs from the original saved metrics.")
    return report, records


def verify_test_selection(validation, test):
    if validation is None:
        raise ValueError("Test results require a complete matching validation report.")
    selected, _ = select_configurations(validation)
    expected = {name: validation["configurations"][name] for name in selected}
    if (test["status"] != "complete" or test["configurations"] != expected
            or test["provenance"] != validation["provenance"]):
        raise ValueError("Test provenance or configurations differ from the displayed validation selection.")


def context_results():
    gr.Markdown("## M3 Context Strategy Comparison\nThe controlled study uses the original corpus and the same M2 checkpoint. "
                "Validation chooses configurations; test results are reported separately. These metrics do not score live questions.")
    validation_report = None
    for stage in ("validation", "test"):
        directory = EXPERIMENT_DIR / stage
        try:
            report, _ = load_view_report(directory, stage)
            if stage == "test":
                verify_test_selection(validation_report, report)
        except ValueError as error:
            gr.Markdown(f"**{stage.title()}: Not evaluated.** No complete, verified report is available.")
            if (directory / "results.json").exists():
                gr.Textbox(value=str(error), label="Experiment artifact error", interactive=False)
            continue
        if stage == "validation":
            validation_report = report
        if stage == "validation" and report["status"] == "complete":
            try:
                selected, recommendation = select_configurations(report)
            except ValueError:
                gr.Markdown("Validation recommendation unavailable: this report does not match the full predeclared grid.")
            else:
                best = next(row for row in report["summaries"] if row["config_id"] == recommendation)
                gr.Markdown(f"**Validation-selected recommendation: {recommendation}** "
                            f"(Token F1 {best['token_f1']:.2f}%). Selected configurations: {', '.join(selected)}. "
                            "This choice uses validation scores only; individual answers can still regress.")
        with gr.Accordion(f"{stage.title()} · {report['question_count']} questions · {report['status']}", open=stage == "test"):
            if report["status"] != "complete":
                gr.Markdown("**Smoke test only. This report cannot establish a best strategy.**")
            frame = pd.DataFrame(report["summaries"]).set_index("config_id")
            quality = frame[list(METRICS)].copy()
            if stage == "test":
                quality.loc["Historical Kaggle M3"] = [report["historical_baseline"][metric] for metric in METRICS]
            gr.Markdown("M3-A below is **newly reproduced** in the same runtime as the alternatives. "
                        "The historical Kaggle baseline is labelled separately.")
            gr.Dataframe(value=quality.round(3).reset_index(), interactive=False, label="Calculated answer metrics (%)")
            gr.Plot(comparison_plot(quality, f"{stage.title()} answer quality", "Score (%)"))
            tokens = pd.DataFrame(frame.rank_tokens.tolist(), index=frame.index, columns=["Rank 1", "Rank 2", "Rank 3"])
            gr.Plot(comparison_plot(tokens, "Mean tokens supplied per retrieval rank", "Tokens"))
            gr.Dataframe(value=frame[["input_tokens", "available_context_tokens", "unused_tokens",
                "fully_included_gold_passages", "supplied_gold_passage", "omitted_passages",
                "non_gold_passages_included", "lower_ranked_passages_included"]].round(3).reset_index(),
                interactive=False, label="Calculated context diagnostics")
            truncation = frame[["gold_passage_truncation_rate", "included_passage_truncation_rate"]] * 100
            gr.Plot(comparison_plot(truncation, "Truncation among supplied passages", "Percent"))
            gr.Markdown("Gold truncation is conditional on including a gold passage. Omission is counted separately. "
                        "A non-gold or lower-ranked passage is not automatically irrelevant.")
            latency = pd.DataFrame(frame.latencies.tolist(), index=frame.index)
            gr.Plot(comparison_plot(latency, "Mean measured inference latency", "Seconds"))
            gr.Markdown(report["provenance"]["timing"] + " GPU memory was not measured when CUDA was unavailable.")
            paired = pd.DataFrame(report["paired_comparisons"])
            gr.Dataframe(value=paired, interactive=False, label="Paired Token F1 differences from reproduced M3-A")
            if not paired.empty:
                gr.Plot(comparison_plot(paired.set_index("config_id")[["improved", "worsened", "unchanged"]],
                                        "Per-question changes", "Questions"))
            gr.Markdown("Intervals are paired bootstrap intervals for the mean F1 difference in percentage points. "
                        "The previously examined test set is not an untouched external benchmark. Text overlap does not verify legal correctness.")
            gr.File(value=str(directory / "results.json"), label="Download calculated results and provenance", interactive=False)
            if stage == "test" and (directory / "qualitative_cases.json").exists():
                gr.File(value=str(directory / "qualitative_cases.json"), label="Download five cases with full contexts and predictions", interactive=False)
            if stage == "test":
                review = ROOT / "docs/context_selection_review.json"
                narrative = ROOT / "docs/context_selection_qualitative.md"
                try:
                    matches = json.loads(review.read_text())["predictions_sha256"] == report["predictions_sha256"]
                except (OSError, ValueError, KeyError):
                    matches = False
                with gr.Accordion("Qualitative error analysis", open=False):
                    if matches and narrative.is_file():
                        gr.Markdown(narrative.read_text(encoding="utf-8"))
                    else:
                        gr.Markdown("Not reviewed for this exact experiment output. The case packet contains the evidence needed for review.")
