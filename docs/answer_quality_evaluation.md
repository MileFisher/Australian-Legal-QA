# Evaluation beyond lexical overlap

Factual Correctness scoring is **excluded**, following the revised request. Existing Exact Match, Token F1, ROUGE-L, checkpoints, retrieval strategies, allocation rules and completed ablation outputs are unchanged. This extension evaluates saved answers only.

## Completed semantic evaluation

BERTScore was computed for **2,636 predictions**: 441 historical test predictions (147 each for M1, M2 and M3), 1,460 reproduced validation predictions (146 across ten configurations), and 735 reproduced test predictions (147 across the five validation-selected configurations). Development smoke runs, partial runs and ad hoc live checks are excluded; they are not additional benchmark cohorts. No full reproduced M1/M2 benchmark predictions or historical M1/M2 validation predictions are available in these saved study artifacts.

The evaluator is **bert-score 0.3.13**, with **BAAI/bge-small-en-v1.5**, snapshot **5c38ec7c405ec4b44b94cc5a9bb96e735b38267a**, layer 6, fast tokenizer, CPU, batch size 16, four PyTorch threads, no IDF weighting and no baseline rescaling. It uses contextual token matching through the BERTScore implementation, not sentence-vector cosine similarity. This is a custom encoder configuration, not the package's standard RoBERTa-large configuration. Scores must not be compared across encoders or preprocessing settings. Encoder file hashes and runtime versions accompany the results. Overlength inputs are rejected instead of silently scored as truncated prefixes.

| Cohort | System | Mean BERTScore precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Historical test | M1 | 0.56323 | 0.43490 | 0.48775 |
| Historical test | M2 | 0.86534 | 0.64816 | 0.73585 |
| Historical test | M3 | 0.78831 | 0.74216 | 0.75973 |
| Reproduced test | M3-A | 0.78871 | 0.73935 | 0.75820 |
| Reproduced test | M3-B | 0.85958 | 0.78763 | 0.81761 |
| Reproduced test | M3-C-k2 | 0.84136 | 0.78647 | 0.80827 |
| Reproduced test | M3-D-80-15-5 | 0.84121 | 0.78464 | 0.80693 |
| Reproduced test | M3-E-200-30 | 0.81438 | 0.77374 | 0.78948 |

M3-B also has the highest **validation** BERTScore F1, **0.81709**, versus A at **0.77020**, weighted 80/15/5 at **0.81148**, priority depth 3 at **0.80962**, and priority depth 2 at **0.80949**. All ten validation configurations are included in the downloadable summary. This supports retaining the original validation-selected M3-B; it does not establish superiority in completeness or grounding. No strategy was selected using test scores, and family hyperparameters were not retuned. There is no overall accuracy score.

![Validation semantic scores](figures/quality_validation_semantic.png)

![Test semantic scores](figures/quality_test_semantic.png)

The [JSON summary](answer_quality_summary.json) records paired B-minus-A semantic F1 differences and 95% paired bootstrap intervals (2,000 resamples, seed 42), on the raw BERTScore scale. These are descriptive, encoder-specific intervals, without multiple-comparison correction. [Summary CSV](answer_quality_summary.csv) includes metric-specific denominators. Null values mean not evaluated or not applicable, never zero.

## Seven cases revisited

The original [qualitative review](context_selection_qualitative.md) remains unchanged. New [case scores](answer_quality_cases.csv) include all 56 historical/reproduced answers for IDs 12, 14, 54, 74, 84, 125 and 143.

| Case | Reproduced A F1 | B F1 | Interpretation from the previously inspected texts |
| --- | ---: | ---: | --- |
| 12 | 0.6750 | 0.9200 | Later appeal grounds recovered; E scores 0.9635. |
| 14 | 0.8356 | 0.7528 | B omits the key amount and adds injury details. |
| 54 | 0.9451 | 0.9451 | All reproduced answers match; historical interference did not recur. |
| 74 | 0.7082 | 0.9702 | B states approval instead of another council's application. |
| 84 | 0.7045 | 0.5733 | B reverses the negative statement despite complete source evidence. |
| 125 | 0.6172 | 0.6687 | B improves overlap but omits legal qualifications and submission framing. |
| 143 | 0.8795 | 0.9079 | B still omits/reassembles operative content; C/D score 0.9268 despite omissions. |

These examples show why semantic similarity cannot certify correct parties, negation, amounts, dates, outcomes, qualifications or supported claims. This is a selected explanatory sample, not a fresh independent human validation study.

## Optional completeness and grounding evaluation

The versioned rubric in `quality_evaluation.py` defines:

- **Completeness:** accurately included essential requested facts divided by all essential requested facts. A separate `complete` indicator requires all facts. An unassessable source/reference conflict yields null completeness.
- **Faithfulness (M3):** supported atomic factual claims divided by all generated factual claims, assessed solely against the supplied context. Zero claims yields null, not perfect faithfulness. The aggregate is a mean of per-answer proportions, with its evaluated-answer count.
- **Evidence sufficiency (M3):** whether the supplied context contains all information necessary to answer correctly, independently of what the answer actually says. This is distinct from retrieval hit rate and full-passage inclusion.

M1/M2 have null grounding fields. Reproduced M3 uses the saved `context_text`; historical M3 context is reconstructed from logged used excerpts in rank order. Historical full input IDs were not exported, so this reconstruction is not claimed to be a byte-identical historical prompt. Original legal evidence is the verified dataset source excerpt, not an independently downloaded full judgment or current-law check.

Each judge request contains one anonymous answer, question, reference, original source and supplied context. No generating model name, strategy, cohort, rank, previous score or historical annotation is supplied. Opaque identifiers map results locally; request order is shuffled with seed 42. The rubric treats source text as data, requires exact source/context quotations, and explicitly checks sensitive legal details. Exact quotations validate traceability, not entailment. Claim decomposition and essential-fact lists still require human review and can differ between answers.

A configured command adapter receives one UTF-8 JSON request on standard input, including evaluator model/revision/temperature/seed, and returns one rubric-shaped JSON object on standard output. The adapter must call the chosen LLM with these settings, enforce structured output, reject context overflow without truncating, and keep secrets in environment variables. It runs without a shell. Use an immutable model revision where supported; temperature zero does not guarantee deterministic remote inference. Raw valid judgments and failures are retained. Failed records remain unscored, and metric sample sizes disclose partial coverage. No adapter is invoked by default or by the application.

Example configuration (replace with an installed adapter; this is not a working model):

```json
{"model":"chosen-evaluator","revision":"immutable-revision","temperature":0,"seed":42,"command":["python","path/to/adapter.py"],"timeout_seconds":120}
```

**Actual status:** no LLM evaluator is configured, so completeness, faithfulness and evidence sufficiency are **Not evaluated**. No independently completed human annotations were supplied: manual comparisons = **0**, agreement = **not evaluated**. There are no measured disagreements to report; this is not evidence of agreement.

The exported blind review packet has **156 records**: all eight available systems/cohorts for the seven requested test cases (56), plus all ten configurations for ten validation questions randomly sampled with seed 42 (100). An independent reviewer fills `reviewer` and `judgment`, retaining IDs; submit only completed records. `--manual` compares their derived metrics with the judge's for the exact same saved answers, recording every derived-score disagreement and exact agreement across derived metrics. Equal scores do not imply agreement about claim segmentation or reasoning; reviewers must also compare the raw judgments. Reviewers should independently verify the reference, essential facts and claim segmentation, especially negation and qualification errors. The sample is too small and partly deliberately selected to establish population-wide legal accuracy. No revised strategy selection is made without reviewed validation judgments.

## Reproduction

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-evaluation.txt
.venv/Scripts/python.exe scripts/evaluate_answer_quality.py --encoder PATH_TO_LOCAL_SNAPSHOT --layers 6
.venv/Scripts/python.exe scripts/summarize_answer_quality.py
```

Runs write new directories and refuse to overwrite an existing one. Use `--output experiments/answer_quality_another_run` for another run. The application reads `experiments/answer_quality_v2/`; restart it after publishing results. To reuse semantic measurements without encoder inference, use `--semantic-from PATH_TO_PREVIOUS_RUN` with a new output directory. Source hashes, record IDs and saved texts must match. The completed local run reused the semantic scores computed before removal of the deferred correctness field; those scores do not depend on the rubric.

For an optional judge run add `--judge-config PATH` and, once independently reviewed, `--manual PATH`. Keep the same semantic scores via `--semantic-from`. No QA model inference or retraining is involved. Result files contain source/code hashes, evaluator configuration, per-answer scores, raw responses, request rubric and sample sizes. Raw QA text remains in ignored experiment directories; only numeric summaries and plots are versioned. Original evaluation files are never overwritten.

Implementation reference: [BERTScore official repository](https://github.com/Tiiiger/bert_score). Its configurable encoder, token precision/recall/F1, tokenizer and rescaling choices are recorded explicitly here.

## Verification

The full suite passed **90 tests**. New tests cover blinded payloads, negation with sufficient evidence, exact support quotations, non-RAG/empty-claim denominators, separate cohorts, manual-score disagreements, duplicate annotations, missing/tampered reports, and structured command-adapter execution using a test double. A further 14 targeted tests passed after final provenance changes. The populated dashboard was checked in a browser at 360, 390, 768 and 1,440 pixels with no page errors. No QA answers were regenerated. Judge adapter testing is not an actual LLM evaluation, and no human validation scores are claimed.
