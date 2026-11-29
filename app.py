"""Three-tab, local Gradio demonstration of the completed legal QA experiments."""

import html
import json
import logging
import os
import zipfile
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_DIR, MODEL_DIRS, EXPANDED_DIR, CORPUS_CHOICES
from inference import ModelLoadingError, get_engine, validate_question
from context_strategies import ContextConfig, STRATEGIES, validation_grid
from context_views import context_results

DISCLAIMER = (
    "**Academic research demonstration — not legal advice.** These small experimental "
    "models can generate incorrect or invented answers. Retrieved passages are search "
    "results, not verified supporting citations. Do not rely on this application for legal decisions."
)
RETRIEVAL_NOTE = (
    "BM25 ranks text similarity, not legal validity. The passages below are **not verified "
    "supporting citations**. Only the displayed token excerpts were supplied to M3."
)
LIMITATIONS = """
- The corpus contains QA-derived excerpts from NSW and Commonwealth court decisions,
  not complete judgments or a comprehensive, current legal collection.
- The corpus includes source passages associated with held-out questions; QA pairs are
  never indexed. Retrieval diagnostics may be optimistic relative to a full-judgment corpus.
- The 512-token budget can remove answer-bearing text, even when retrieval finds the gold passage.
- M1 and M2 used only 1,175 training QA pairs, expanded into question-only and question-with-context formats.
  M3 reuses M2 without further training. All models can hallucinate or repeat text.
- Exact Match, Token F1 and the notebook's normalized ROUGE-L variant measure text overlap,
  not factual or legal correctness. New questions have no reference-based quality scores.
- Five cases were deliberately selected for error analysis and are not a random sample.
  Missing manual annotations are shown as unfilled.
- M1 split hashes were not saved. M2 archive losses differ slightly from the displayed M2 notebook
  run; this dashboard reads the supplied archives. Neither source has been changed.
- CPU, GPU, library versions and batch sizes can change beam-search outputs. Local reproduction
  results are documented in README.md; the historical metrics below remain unchanged.
"""
EXAMPLES = [
    "What factors may a court consider when deciding whether to grant an extension of time?",
    "What is the difference between an appeal and judicial review?",
    "When can a court order a party to pay legal costs?",
]


def evidence_html(evidence):
    """Escape all source/model text; only original HTTP(S) URLs become links."""
    cards = []
    for item in evidence:
        escape = lambda value: html.escape(str(value), quote=True)
        url = str(item.get("url", ""))
        parsed = urlparse(url)
        link = (f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">{escape(url)}</a>'
                if parsed.scheme in ("http", "https") and parsed.netloc else escape(url or "Not recorded"))
        positions = "".join(f"<li>Context position {int(s['context_order'])}: source tokens "
                            f"[{int(s['token_start'])}, {int(s['token_end'])}), characters "
                            f"[{int(s['char_start'])}, {int(s['char_end'])})"
                            + (f" · Chunk BM25: {float(s['chunk_score']):.6f}" if s.get('chunk_score') is not None else "")
                            + "</li>" for s in item.get("segments", []))
        cards.append(f"""
        <article class="passage">
          <h3>Rank {escape(item['rank'])} · {escape(item['citation'])}</h3>
          <p>BM25 score: {float(item['bm25_score']):.6f} · Passage: {escape(item['passage_id'])}</p>
          <p class="source-link">Original source: {link}</p>
          <p>{escape(item.get('source_name', 'Original experiment'))} · Version: {escape(item.get('source_version', 'Original experiment'))}
          · Date: {escape(item.get('document_date') or 'Not recorded')} · {escape(item.get('location', 'Original source excerpt'))}</p>
          <p><strong>{int(item['used_tokens'])} / {int(item['full_tokens'])} source tokens supplied</strong>
          · Truncated: {'Yes' if item['truncated'] else 'No'}</p>
          <p>Included in model input: {'Yes' if item['used_tokens'] else 'No'}</p>
          <ul>{positions}</ul>
          <h4>Actual text supplied to the model</h4>
          <div class="source-text">{escape(item['used_text'])}</div>
          <details><summary>Full source text</summary>
          <div class="source-text">{escape(item['full_source_text'])}</div></details>
        </article>""")
    return "\n".join(cards)


def timing(answer):
    return f"{answer.seconds:.2f} s · {answer.input_tokens} input tokens" + (f" · {answer.warning}" if answer.warning else "")


def make_context_config(strategy, top_k=3, weights="70/20/10", chunk_tokens=225, overlap_tokens=40):
    depth = 3 if strategy == "M3-A" else 1 if strategy == "M3-B" else int(top_k)
    return ContextConfig(strategy, top_k=depth, weights=tuple(float(x) / 100 for x in weights.split("/")),
                         chunk_tokens=int(chunk_tokens), overlap_tokens=int(overlap_tokens))


def configure_strategy(strategy):
    return (gr.update(value=1 if strategy == "M3-B" else 3, interactive=strategy not in ("M3-A", "M3-B")),
            gr.update(visible=strategy == "M3-D"), gr.update(visible=strategy == "M3-E"),
            gr.update(visible=strategy == "M3-E"))


def context_evidence_html(answer):
    context = answer.context
    details = (f"<p><strong>{html.escape(answer.strategy)}</strong> · "
               f"{len(context.input_ids)} input tokens · {context.available_context_tokens} context-token budget · "
               f"{context.unused_tokens} unused tokens</p>"
               f"<details><summary>Actual decoded model input (EOS excluded from display)</summary>"
               f"<div class='source-text'>{html.escape(context.prompt_text)}</div></details>")
    return details + evidence_html(answer.evidence)


def generate_answer(question, corpus="original", strategy="M3-A", top_k=3, weights="70/20/10",
                    chunk_tokens=225, overlap_tokens=40, artifact_error=""):
    if artifact_error:
        return "", "", "", artifact_error
    try:
        question = validate_question(question)
        config = make_context_config(strategy, top_k, weights, chunk_tokens, overlap_tokens)
        answer = get_engine().answer_context(question, config, corpus=corpus)
        label = "Original baseline" if strategy == "M3-A" and corpus == "original" else "Experimental configuration"
        status = f"Generated on {get_engine().device}. Corpus: {corpus}. Strategy: {strategy}. {label}."
        return answer.text, timing(answer), context_evidence_html(answer), status + (" " + answer.warning if answer.warning else "")
    except (ValueError, ModelLoadingError) as error:
        return "", "", "", f"Unable to generate: {error}"
    except Exception:
        logging.exception("Generation failed")
        return "", "", "", "Generation failed. Check the terminal for details. Try a shorter question or restart with LEGAL_QA_DEVICE=cpu."


def compare_models(question, corpus="original", artifact_error=""):
    if artifact_error:
        return ("",) * 7 + (artifact_error,)
    try:
        question = validate_question(question)
        answers = get_engine().compare(question, corpus=corpus)
        outputs = []
        for answer in answers:
            outputs.extend([answer.text, timing(answer)])
        warning = " All retrieved BM25 scores are zero; results may be unrelated." if all(e["bm25_score"] <= 0 for e in answers[2].evidence) else ""
        return (*outputs, evidence_html(answers[2].evidence), f"Generated on {get_engine().device}. M3 corpus: {corpus}." + warning)
    except (ValueError, ModelLoadingError) as error:
        return ("",) * 7 + (f"Unable to compare: {error}",)
    except Exception:
        logging.exception("Comparison failed")
        return ("",) * 7 + ("Comparison failed. Check the terminal for details. Try a shorter question or restart with LEGAL_QA_DEVICE=cpu.",)


def compare_context_answers(question, corpus, names, artifact_error=""):
    if artifact_error:
        return "", artifact_error
    try:
        question = validate_question(question)
        grid = validation_grid()
        names = ["M3-A"] + [name for name in dict.fromkeys(names or []) if name != "M3-A"]
        if any(name not in grid for name in names):
            raise ValueError("Choose a listed context configuration.")
        answers = get_engine().compare_contexts(question, [grid[name] for name in names], corpus)
        parts = []
        for name, answer in zip(names, answers):
            parts.append(f"<section class='passage'><h3>{html.escape(name)}</h3>"
                         f"<div class='source-text'>{html.escape(answer.text)}</div>"
                         f"<p>{html.escape(timing(answer))}</p><details><summary>Input and evidence</summary>"
                         + context_evidence_html(answer) + "</details></section>")
        return "".join(parts), f"Generated {len(answers)} M3 configurations on {get_engine().device}. Corpus: {corpus}. Live answers have no reference-based scores."
    except (ValueError, ModelLoadingError) as error:
        return "", f"Unable to compare contexts: {error}"
    except Exception:
        logging.exception("Context comparison failed")
        return "", "Context comparison failed. Check the terminal for details."


def load_results():
    """Historical data is used only by the results tab, never by live inference."""
    return {
        "histories": {name: pd.read_csv(path / "training_history.csv") for name, path in MODEL_DIRS.items()},
        "checkpoints": {name: json.loads((path / "best_checkpoint.json").read_text()) for name, path in MODEL_DIRS.items()},
        "metrics": pd.read_csv(DATA_DIR / "answer_metrics.csv"),
        "retrieval": json.loads((DATA_DIR / "retrieval_metrics.json").read_text()),
        "cases": pd.read_csv(DATA_DIR / "five_case_analysis.csv").fillna(""),
        "predictions": pd.read_csv(DATA_DIR / "test_predictions.csv").fillna(""),
    }


def loss_plot(history, name, checkpoint):
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(6, 3.3))
        ax.plot(history.epoch, history.train_loss, "o-", label="Training", color="#17365d")
        ax.plot(history.epoch, history.val_loss, "s-", label="Validation", color="#6b879e")
        ax.axvline(checkpoint["best_epoch"], color="#94a3b8", linestyle="--", label="Best checkpoint")
        ax.set(title=name, xlabel="Epoch", ylabel="Token-weighted cross-entropy loss", xticks=history.epoch)
        ax.legend()
        ax.grid(alpha=0.15)
        fig.tight_layout()
        plt.close(fig)
        return fig


def results_tab(artifact_error=""):
    gr.Markdown("## Original experimental results\nSaved Kaggle evaluation on the same **147 held-out questions**. These are historical results, not scores for your question.")
    try:
        if artifact_error:
            raise ValueError(artifact_error)
        data = load_results()
    except (OSError, ValueError, KeyError) as error:
        gr.Textbox(value=f"Results unavailable: {error}. Run python scripts/prepare_artifacts.py.", label="Artifact status", interactive=False)
        gr.Markdown(LIMITATIONS)
        return
    with gr.Row():
        for name in ("M1", "M2"):
            with gr.Column(min_width=300):
                checkpoint = data["checkpoints"][name]
                gr.Plot(value=loss_plot(data["histories"][name], name, checkpoint), label=f"{name} training history")
                gr.Markdown(f"**{name} best checkpoint:** epoch {checkpoint['best_epoch']} · validation loss {checkpoint['best_val_loss']:.6f}")
    gr.Markdown("### Answer quality\nPercentages, displayed to two decimal places. ROUGE-L is the notebook's normalized word-token LCS F1 variant.")
    gr.Dataframe(value=data["metrics"].round(2).rename(columns={"system": "System", "exact_match": "Exact Match (%)", "token_f1": "Token F1 (%)", "rouge_l_f1": "ROUGE-L F1 (%)"}), interactive=False, label="Saved answer_metrics.csv")
    gr.Markdown("### Retrieval evaluation\nHit rates and MRR are on a 0–1 scale. A gold-passage hit does not establish answer correctness or show that its useful text survived truncation.")
    retrieval_labels = {"document_hit_at_3": "Document Hit@3", "gold_passage_hit_at_3": "Gold passage Hit@3", "gold_passage_mrr_at_3": "Gold passage MRR@3"}
    gr.Dataframe(value=pd.DataFrame([(retrieval_labels[key], value) for key, value in data["retrieval"].items()], columns=["Diagnostic", "Saved value"]).round(6), interactive=False, label="Saved retrieval_metrics.json · display rounded to six decimals")
    gr.Markdown("### Five selected test cases\nOriginal references and generated outputs from five_case_analysis.csv. These are saved examples, not live responses.")
    for _, case in data["cases"].iterrows():
        with gr.Accordion(f"Test {case['test_id']} · {case['selection']}", open=False):
            gr.Textbox(value=case["question"], label="Question", interactive=False)
            gr.Textbox(value=case["reference_answer"], label="Original reference answer", interactive=False, lines=3)
            with gr.Row():
                for name in ("M1", "M2", "M3"):
                    gr.Textbox(value=case[f"{name}_prediction"], label=f"{name} · saved generated answer", interactive=False, lines=5)
            gr.Textbox(value=case["manual_error_cause"] or "Unfilled in original artifact", label="Original manual error cause", interactive=False)
            gr.Textbox(value=case["manual_analysis"] or "Unfilled in original artifact", label="Original manual analysis", interactive=False)
            gr.Markdown(RETRIEVAL_NOTE)
            gr.HTML(evidence_html(json.loads(case["retrieved_evidence"])))
    with gr.Accordion("All 147 original reference and generated answers", open=False):
        columns = ["test_id", "question", "reference_answer", "M1_prediction", "M2_prediction", "M3_prediction"]
        gr.Dataframe(value=data["predictions"][columns], interactive=False, label="Saved test_predictions.csv")
    gr.Markdown("### Experimental limitations\n" + LIMITATIONS)


def corpus_description(choice):
    if choice == "original":
        return "Original experiment: **1,696 passages / 1,690 documents**. Saved metrics apply only to this corpus."
    try:
        manifest = json.loads((EXPANDED_DIR / "manifest.json").read_text(encoding="utf-8"))
        return (f"Expanded pilot: **{manifest['passages']:,} passages / {manifest['documents']:,} documents**, "
                f"including {manifest['source_documents']} additional source documents. Snapshot: {manifest['created_at'][:10]}. "
                "Contains dated legislation and judgments; not comprehensive or guaranteed current. "
                "Original metrics do not apply. Source dates and versions appear with each passage.\n\n"
                "Sources: [Open Australian Legal Corpus, Isaacus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus) "
                "([licence and source notices](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus/blob/ef45e3fec41a960919a31149eee6dab9aa39f725/LICENCE.md)). "
                "Documents are extracted into text and divided into excerpts. "
                + manifest["source_manifest"].get("federal_attribution", "")
                + " [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).")
    except (OSError, ValueError, KeyError):
        return "Expanded corpus is not prepared. Run `python scripts/prepare_expanded_corpus.py --download`, then restart the app."


def build_app(artifact_error=""):
    with gr.Blocks(title="Australian Legal QA", analytics_enabled=False) as demo:
        gr.Markdown("# Australian Legal QA\nA comparative NLP study · T5 from scratch, fine-tuned T5, and retrieval-augmented generation")
        gr.Markdown(DISCLAIMER, elem_id="disclaimer")
        corpus_choice = gr.Radio(CORPUS_CHOICES, value="original", label="Retrieval corpus for M3")
        corpus_status = gr.Markdown(corpus_description("original"))
        if artifact_error:
            gr.Textbox(value=artifact_error, label="Artifact verification failed", interactive=False)
        with gr.Tabs():
            with gr.Tab("Legal Question Answering"):
                gr.Markdown("## Ask a legal question\nM3 retrieves legal passages and generates an answer with the fine-tuned M2 checkpoint.")
                question = gr.Textbox(label="Legal question (English)", placeholder="Enter a question about Australian law…", lines=3, max_length=10000)
                with gr.Accordion("Advanced retrieval configuration", open=False):
                    strategy_choice = gr.Dropdown([(f"{key} · {name}", key) for key, name in STRATEGIES.items()],
                                                  value="M3-A", label="Context selection strategy")
                    with gr.Row():
                        depth = gr.Dropdown([1, 2, 3], value=3, label="Retrieval depth (Top-k)", interactive=False)
                        gr.Number(value=512, label="Maximum input tokens (fixed for this study)", interactive=False)
                    weights = gr.Dropdown(["70/20/10", "60/30/10", "80/15/5"], value="70/20/10", label="Rank weights (%)", visible=False)
                    with gr.Row():
                        chunk_tokens = gr.Dropdown([200, 225, 250], value=225, label="Chunk size (tokens)", visible=False)
                        overlap_tokens = gr.Dropdown([30, 40, 50], value=40, label="Chunk overlap (tokens)", visible=False)
                    gr.Markdown("M3-A preserves the original top-three round-robin baseline. Other configurations are experimental. "
                                "The controlled evaluation uses the original corpus; custom settings and expanded-corpus combinations may be **Not evaluated**. "
                                "Longer inputs are not evaluated.")
                with gr.Row():
                    generate = gr.Button("Generate Answer", variant="primary", interactive=not artifact_error)
                    clear = gr.Button("Clear")
                gr.Examples(EXAMPLES, question, label="Example questions · click to fill, then generate")
                status = gr.Textbox(label="Status", interactive=False, max_lines=4)
                answer = gr.Textbox(label="M3 · generated answer", interactive=False, lines=5)
                elapsed = gr.Textbox(label="Inference time", interactive=False)
                gr.Markdown("First request loads both checkpoints once. Timing excludes loading and queue wait; M3 includes retrieval, input preparation and generation. CPU generation can take several seconds.")
                gr.Markdown("### Retrieved legal passages\n" + RETRIEVAL_NOTE)
                evidence = gr.HTML()
                event = generate.click(partial(generate_answer, artifact_error=artifact_error),
                    [question, corpus_choice, strategy_choice, depth, weights, chunk_tokens, overlap_tokens],
                    [answer, elapsed, evidence, status], api_name="answer", concurrency_id="models", concurrency_limit=1)
                clear.click(lambda: ("",) * 5, None, [question, answer, elapsed, evidence, status], cancels=[event], queue=False, api_name=False)
                strategy_choice.change(configure_strategy, strategy_choice, [depth, weights, chunk_tokens, overlap_tokens], queue=False, api_name=False)
                for control in (strategy_choice, depth, weights, chunk_tokens, overlap_tokens):
                    control.change(lambda: ("",) * 4, None, [answer, elapsed, evidence, status], cancels=[event], queue=False, api_name=False)
            with gr.Tab("Model Comparison"):
                gr.Markdown("## Compare the three systems\nOne question, three independently generated answers using the original decoding settings.")
                shared_question = gr.Textbox(label="Shared legal question (English)", lines=3, max_length=10000)
                with gr.Row():
                    compare = gr.Button("Compare All Models", variant="primary", interactive=not artifact_error)
                    comparison_clear = gr.Button("Clear")
                comparison_status = gr.Textbox(label="Status", interactive=False)
                outputs = []
                with gr.Row():
                    for name, strategy in [
                        ("M1", "T5-small trained from random initialization; question-only inference."),
                        ("M2", "Pretrained T5-small fine-tuned on Australian legal QA; question-only inference."),
                        ("M3", "BM25 retrieval + the same loaded M2 model; question and context inference."),
                    ]:
                        with gr.Column(min_width=260):
                            gr.Markdown(f"### {name}\n{strategy}")
                            outputs.extend([gr.Textbox(label=f"{name} · generated answer", interactive=False, lines=8), gr.Textbox(label=f"{name} inference time", interactive=False)])
                gr.Markdown("Timing excludes model loading and queue wait. M3 includes retrieval. Both trained checkpoints used question-only and question-with-context examples during training.")
                gr.Markdown("### M3 retrieved passages\n" + RETRIEVAL_NOTE)
                comparison_evidence = gr.HTML()
                comparison_event = compare.click(partial(compare_models, artifact_error=artifact_error), [shared_question, corpus_choice], outputs + [comparison_evidence, comparison_status], api_name="compare", concurrency_id="models", concurrency_limit=1)
                comparison_clear.click(lambda: ("",) * 9, None, [shared_question] + outputs + [comparison_evidence, comparison_status], cancels=[comparison_event], queue=False, api_name=False)
                gr.Markdown("## Compare M3 context strategies\nUse the shared question above. M3-A is always generated as the baseline; "
                            "the selected alternatives reuse the same M2 checkpoint. The three-model comparison above retains M3-A.")
                context_choices = gr.CheckboxGroup([name for name in validation_grid() if name != "M3-A"],
                    value=["M3-B", "M3-C", "M3-D-70-20-10", "M3-E-225-40"], label="Alternative M3 configurations")
                context_compare = gr.Button("Compare Context Strategies", interactive=not artifact_error)
                context_status = gr.Textbox(label="Context comparison status", interactive=False)
                context_comparison = gr.HTML()
                context_event = context_compare.click(partial(compare_context_answers, artifact_error=artifact_error),
                    [shared_question, corpus_choice, context_choices], [context_comparison, context_status],
                    api_name="compare_contexts", concurrency_id="models", concurrency_limit=1)
                comparison_clear.click(lambda: ("", ""), None, [context_comparison, context_status], cancels=[context_event], queue=False, api_name=False)
                context_choices.change(lambda: ("", ""), None, [context_comparison, context_status], cancels=[context_event], queue=False, api_name=False)
            with gr.Tab("Experimental Results"):
                results_tab(artifact_error)
                if not artifact_error:
                    context_results()
                    from quality_views import quality_results
                    quality_results()
        corpus_choice.change(lambda choice: (corpus_description(choice),) + ("",) * 14,
                             corpus_choice, [corpus_status, answer, elapsed, evidence, status] + outputs + [comparison_evidence, comparison_status, context_comparison, context_status],
                             cancels=[event, comparison_event, context_event], queue=False, api_name=False)
        gr.Markdown("Local checkpoints · Input 512 tokens · Output up to 192 tokens · Beam size 4 · No sampling")
    return demo.queue(default_concurrency_limit=1, max_size=8)


CSS = """
.gradio-container {width: 100% !important; min-width: 0 !important; max-width: min(1200px, 100vw) !important; margin: auto;}
.gradio-container .main {width: 100%; min-width: 0;}
.gradio-container .tabs {min-width: 0;}
#disclaimer {background: #eef2f7; border-left: 4px solid #17365d; padding: 16px; border-radius: 8px;}
.passage {border: 1px solid #dbe2ea; border-radius: 10px; padding: 18px; margin: 14px 0; color: #172b44; background: white;}
.passage h3 {font-size: 17px; margin: 0 0 10px;}
.passage h4 {font-size: 14px; margin: 12px 0 8px;}
.passage p {font-size: 13px; margin: 6px 0;}
.source-text {white-space: pre-wrap; overflow-wrap: anywhere; max-height: 320px; overflow-y: auto; background: #f5f7fa; padding: 12px; border-radius: 6px; line-height: 1.6;}
.source-link {overflow-wrap: anywhere;}
.passage details {margin-top: 12px;}
.passage summary {cursor: pointer; font-weight: 600; padding: 8px 0;}
"""


def prepare_startup():
    from scripts.prepare_artifacts import prepare_artifacts
    try:
        prepare_artifacts()
        return ""
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        logging.warning("Artifact preparation: %s", error)
        return f"Artifact verification failed: {error}. Restore the supplied archives/extractions and restart. Live generation and historical results are disabled until verification succeeds."


def build_theme():
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=["Arial", "sans-serif"], font_mono=["Consolas", "monospace"]).set(
        body_background_fill="#f8fafc", body_background_fill_dark="#f8fafc",
        body_text_color="#172b44", body_text_color_dark="#172b44",
        background_fill_primary="#ffffff", background_fill_primary_dark="#ffffff",
        background_fill_secondary="#f1f5f9", background_fill_secondary_dark="#f1f5f9",
        block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
        input_background_fill="#ffffff", input_background_fill_dark="#ffffff",
        button_primary_background_fill="#17365d", button_primary_background_fill_dark="#17365d",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    )
    # Keep the academic light palette legible even when the OS prefers dark mode.
    values = theme.to_dict()["theme"]
    theme.set(**{key: values[key[:-5]] for key in values if key.endswith("_dark") and key[:-5] in values})
    return theme


if __name__ == "__main__":
    artifact_error = prepare_startup()
    build_app(artifact_error).launch(server_name="127.0.0.1", share=False, inbrowser=False, theme=build_theme(), css=CSS)
