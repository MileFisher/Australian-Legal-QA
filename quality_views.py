"""Separate lexical, semantic, completeness and grounding result panels."""
import gradio as gr
import pandas as pd
from context_views import comparison_plot
from quality_evaluation import load_quality


def quality_results():
    gr.Markdown('## Answer quality beyond lexical overlap\nSaved-answer evaluation; no combined accuracy score. Automated judgments are not verified legal accuracy.')
    try:
        report=load_quality()
    except (OSError, ValueError, KeyError, TypeError):
        gr.Markdown('**Not evaluated:** no complete verified answer-quality report is available.')
        return
    gr.Markdown(report['selection'])
    gr.Markdown(f"Semantic evaluator: **{report['semantic']['status']}**. Optional judge: **{report['judge']['status']}**. "
                f"Independent manual comparisons: **{report['manual_validation']['compared']}**.")
    panels=[('Lexical', ['lexical_exact_match','lexical_token_f1','lexical_rouge_l_f1'],
             'Normalized Exact Match, token F1 and ROUGE-L measure textual overlap (0–1).'),
            ('Semantic', ['semantic_precision','semantic_recall','semantic_f1'],
             'BERTScore compares contextual token embeddings with the reference. Similarity is not factual correctness; encoder settings affect scores.'),
            ('Completeness', ['judged_completeness','judged_complete'],
             'Fraction of essential requested facts accurately covered; complete is all-facts coverage. Judge-defined facts require review. Factual Correctness is excluded from this study.'),
            ('Grounding', ['judged_faithfulness','judged_evidence_sufficiency'],
             'M3 only: faithfulness is supported factual claims / factual claims; zero claims is undefined. Evidence sufficiency asks whether the actual supplied context contains all needed information. Non-M3 is not applicable.')]
    frame=pd.DataFrame(report['summaries'])
    for (cohort,split), group in frame.groupby(['cohort','split'],sort=False):
        with gr.Accordion(f'{cohort.title()} · {split}',open=False):
            for name,columns,explanation in panels:
                gr.Markdown(f'### {name}\n{explanation}')
                table=group[['system','predictions']+columns+[c+'_n' for c in columns]].round(4).astype(object).copy()
                table=table.where(pd.notna(table),'Not evaluated')
                if name=='Grounding':
                    table.loc[table.system.isin(['M1','M2']),columns]='Not applicable'
                labels={c:c.removeprefix('lexical_').removeprefix('semantic_').removeprefix('judged_').replace('_',' ').title() for c in table.columns}
                gr.Dataframe(value=table.rename(columns=labels),interactive=False)
                measured=group.set_index('system')[columns].dropna(axis=1,how='all')
                if not measured.empty:
                    gr.Plot(comparison_plot(measured.rename(columns=labels),name,'Mean score (0–1)'))
    gr.JSON(value=report['semantic'],label='Semantic evaluator configuration')
    gr.JSON(value=report['judge'],label='Judge configuration and coverage')
    gr.JSON(value=report['manual_validation'],label='Manual comparison and disagreements')
