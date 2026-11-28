# M3 context-selection study

## Validation decision

Top-1 retrieval (M3-B) was selected on all 146 original validation questions. It achieved **65.7496% Token F1**, compared with **56.7947%** for the newly reproduced M3-A baseline. The paired mean difference was **+8.9549 percentage points** (95% paired bootstrap interval **+5.7381 to +12.1801**). There were 84 improvements, 44 regressions and 18 unchanged questions. The selected configurations have also completed the full test evaluation below.

| Validation configuration | EM (%) | Token F1 (%) | ROUGE-L F1 (%) |
| --- | ---: | ---: | ---: |
| M3-A | 0.6849 | 56.7947 | 51.4578 |
| M3-B | 1.3699 | 65.7496 | 60.9077 |
| M3-C, depth 2 | 0.6849 | 64.3542 | 59.5279 |
| M3-C, depth 3 | 0.6849 | 64.3216 | 59.5511 |
| M3-D, 70/20/10 | 0.6849 | 62.1349 | 57.1679 |
| M3-D, 60/30/10 | 0.6849 | 61.2770 | 56.4816 |
| M3-D, 80/15/5 | 0.6849 | 64.6777 | 59.8518 |
| M3-E, 200 tokens / 30 overlap | 0.6849 | 59.5105 | 54.6045 |
| M3-E, 225 tokens / 40 overlap | 1.3699 | 58.7258 | 54.0455 |
| M3-E, 250 tokens / 50 overlap | 1.3699 | 59.0391 | 54.2263 |

The frozen test configurations are M3-A, M3-B, M3-C at depth 2, M3-D at 80/15/5 and M3-E at 200/30. Selection maximizes validation Token F1, then Exact Match, then ROUGE-L, with remaining ties following the predeclared order. Test scores do not alter these choices. The narrow difference between rank-priority depths is not evidence that depth 2 is generally superior.

On validation, Top-1 supplies the complete gold passage for 144 questions, compared with 12 for M3-A, and reduces mean input length from 511.62 to 348.10 tokens. It leaves 163.90 tokens unused on average because its single selected passage already fits. This is expected for Top-1 and avoids adding other documents merely to fill the input. The selected chunk method supplies any gold passage for 133 questions, compared with 145 for M3-A. Local chunk ranking can therefore discard correct retrieved evidence; its ability to recover later spans does not guarantee better selection overall. These observations describe the validation data used to choose the configurations.

## Test results and recommendation

All **735 test predictions** are complete. Retain **M3-B (Top-1)** as the recommended experimental strategy for this original corpus: validation selected it before test inference, and its test Token F1 is **66.2381%**, compared with **55.2961%** for reproduced M3-A. The paired gain is **10.9420 percentage points** (95% bootstrap interval **7.8844 to 14.0919**). M3-B improves 89 questions, worsens 36 and leaves 22 unchanged. The original M3-A remains available and remains the default for baseline comparisons.

Historical M3 scored 55.8504% F1; the local reproduced baseline is 0.5543 points lower. Only **70/147 generated strings** match the historical M3 predictions exactly. Matching input IDs therefore does not establish bit-for-bit generation reproduction. The original historical metric files are unchanged.

| Configuration | EM (%) | Token F1 (%) | ROUGE-L (%) |
| --- | --- | --- | --- |
| Historical Kaggle M3 | 0.6803 | 55.8504 | 50.5328 |
| M3-A | 0.6803 | 55.2961 | 49.7189 |
| M3-B | 1.3605 | 66.2381 | 61.7437 |
| M3-C-k2 | 1.3605 | 64.4321 | 59.8886 |
| M3-D-80-15-5 | 1.3605 | 64.2736 | 59.8837 |
| M3-E-200-30 | 0.6803 | 61.1869 | 56.5085 |

M3-A is the newly reproduced baseline. Historical Kaggle scores are separate; paired comparisons below use reproduced M3-A.

## Retrieval and supplied evidence

| Configuration | Document Hit@1 | Document Hit@3 | Gold Hit@1 | Gold Hit@3 | Gold MRR@3 | Supplied gold rate |
| --- | --- | --- | --- | --- | --- | --- |
| M3-A | 0.9864 | 1.0000 | 0.9864 | 1.0000 | 0.9932 | 1.0000 |
| M3-B | 0.9864 | 1.0000 | 0.9864 | 1.0000 | 0.9932 | 0.9864 |
| M3-C-k2 | 0.9864 | 1.0000 | 0.9864 | 1.0000 | 0.9932 | 1.0000 |
| M3-D-80-15-5 | 0.9864 | 1.0000 | 0.9864 | 1.0000 | 0.9932 | 1.0000 |
| M3-E-200-30 | 0.9864 | 1.0000 | 0.9864 | 1.0000 | 0.9932 | 0.9456 |

Retrieval scores describe the fixed top-three diagnostic pool, even for Top-1. The supplied-gold rate measures actual context inclusion; neither verifies that a generated claim is supported.

## Paired test changes

| Configuration | Improved | Worsened | Unchanged | Mean F1 change (pp) | Median F1 change (pp) | 95% bootstrap CI (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| M3-B | 89 | 36 | 22 | 10.9420 | 5.4700 | [7.8844, 14.0919] |
| M3-C-k2 | 77 | 39 | 31 | 9.1360 | 1.8118 | [6.1737, 12.3836] |
| M3-D-80-15-5 | 76 | 37 | 34 | 8.9775 | 1.1765 | [5.9969, 12.1607] |
| M3-E-200-30 | 73 | 50 | 24 | 5.8907 | 0.0000 | [2.8552, 9.1396] |

Intervals use 2,000 paired bootstrap resamples (seed 42) and are descriptive, without a multiple-comparison correction.

## Context and efficiency

| Configuration | Mean input | Rank 1 tokens | Rank 2 tokens | Rank 3 tokens | Unused tokens | Full gold passages | Gold truncation rate | Mean total seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M3-A | 512.0000 | 153.7143 | 155.0884 | 153.7211 | 0.0000 | 10 | 0.9320 | 2.0622 |
| M3-B | 334.4626 | 286.9864 | 0.0000 | 0.0000 | 177.5374 | 145 | 0.0000 | 1.7475 |
| M3-C-k2 | 502.5034 | 286.9864 | 167.0408 | 0.0000 | 9.4966 | 146 | 0.0068 | 2.1043 |
| M3-D-80-15-5 | 512.0000 | 281.4082 | 133.1020 | 48.0136 | 0.0000 | 118 | 0.1973 | 2.0710 |
| M3-E-200-30 | 512.0000 | 207.8980 | 141.7143 | 112.7483 | 0.0000 | 49 | 0.6475 | 2.0772 |

| Configuration | Mean available context | Included passage truncation rate | Mean omitted passages | Mean non-gold included | Mean lower-ranked included |
| --- | --- | --- | --- | --- | --- |
| M3-A | 462.5238 | 0.9433 | 0.0000 | 2.0000 | 2.0000 |
| M3-B | 464.5238 | 0.0000 | 0.0000 | 0.0136 | 0.0000 |
| M3-C-k2 | 463.5238 | 0.4116 | 0.0000 | 1.0000 | 1.0000 |
| M3-D-80-15-5 | 462.5238 | 0.7075 | 0.0000 | 2.0000 | 2.0000 |
| M3-E-200-30 | 462.3605 | 0.7757 | 0.4830 | 1.5714 | 1.5714 |

Gold truncation is conditional on including the gold passage. Omission and non-gold counts are separate fields in results.json; non-gold does not mean irrelevant.

| Configuration | Retrieval (s) | Context (s) | Generation (s) | Total (s) | Peak allocated GPU bytes |
| --- | --- | --- | --- | --- | --- |
| M3-A | 0.0112 | 0.0059 | 2.0452 | 2.0622 | Not measured |
| M3-B | 0.0114 | 0.0018 | 1.7343 | 1.7475 | Not measured |
| M3-C-k2 | 0.0115 | 0.0028 | 2.0900 | 2.1043 | Not measured |
| M3-D-80-15-5 | 0.0114 | 0.0036 | 2.0560 | 2.0710 | Not measured |
| M3-E-200-30 | 0.0114 | 0.0044 | 2.0614 | 2.0772 | Not measured |

Measured instrumented-pipeline latency: one warmed-up engine, per-question batch size 1; load/queue/evaluation excluded. Context timing includes source-offset bookkeeping; M3-A also calls the unchanged baseline builder. Generation includes padding, device transfer and decoding; CUDA synchronized; GPU peak is absolute allocated memory including loaded models.


Top-1 supplies the complete gold passage in **145/147** test questions, compared with **10/147** for A. Its zero gold-truncation rate is conditional on those 145 supplied passages: the gold passage ranks second and is excluded for questions 2 and 70. Rank-priority supplies gold for every question and fully includes 146 passages, yet its F1 remains below Top-1. More complete gold text is therefore not sufficient to establish better generated answers.

The selected chunk strategy improves mean F1 by 5.8907 points over A but excludes all gold text in **8/147** questions, despite perfect gold Hit@3 in its candidate pool. It can recover useful later spans, as in case 12, but local lexical chunk scores can also promote a different document. Its 64.75% gold-truncation rate is conditional on the 139 questions with gold text supplied.

Mean input length falls from 512 to 334.46 tokens for Top-1; its single passage fits completely in every test question, leaving 177.54 tokens unused on average. Mean observed total time is 1.75 seconds for Top-1 and 2.06 seconds for A. These are local instrumented observations, with the timing caveats below.

The [seven-case qualitative review](context_selection_qualitative.md) includes all five requested IDs. Case 74 improves when a competing agreement application is removed. Case 84 becomes factually wrong under Top-1 despite complete correct evidence; case 143 gains F1 while still omitting operative content. These failures preclude treating overlap gains as a guarantee of legal accuracy.

### Calculated charts

![Test answer quality](figures/context_test_answer_quality.png)

![Mean token allocation](figures/context_test_token_allocation.png)

![Conditional passage truncation](figures/context_test_truncation.png)

![Measured inference latency](figures/context_test_latency.png)

![Paired question changes](figures/context_test_paired_changes.png)


## Controlled comparison

The study changes context construction and, where specified, retrieval depth. It holds fixed the original 1,696 passages, 1,690 documents, M2 weights and tokenizer, BM25 parameters (`k1=1.5`, `b=0.75`), 512-token input limit, four beams, 192 maximum new tokens and deterministic decoding. No model was trained. Original notebooks 01–04, ZIPs, checkpoints, predictions and metrics were preserved.

The original splits were recovered with the EDA pipeline and verified against all three hashes recorded in M2's training configuration: 1,175 training, 146 validation and 147 test questions, disjoint by document. See the [implementation audit](context_selection_audit.md). The candidate grid was declared before the full validation run. Ten configurations produce 1,460 validation predictions; the five selected configurations produce 735 test predictions. Development smoke outputs and the earlier partial run are stored separately and excluded from these measurements.

The run uses Python 3.12.0, PyTorch 2.12.0+cpu, Transformers 5.20.2, tokenizers 0.23.1, NumPy 1.26.4 and pandas 2.2.3 on an Intel Core i7-1260P. Batch size is one and PyTorch uses four CPU threads. One engine is warmed before each stage or resumed process; configuration order rotates deterministically per question. Validation was resumed from recorded predictions after an interruption, with identical source, data, configuration and runtime fingerprints. Latency reflects this local instrumented pipeline and may vary with background load and thermal conditions.

M3-A invokes the unchanged original input builder. All 147 test prompt token sequences, 441 passage allocations and retrieval rankings match the original implementation. Its wrapper also tokenizes for source offsets, so context timing is not a comparison of optimized standalone allocators. Timings exclude loading, warm-up, queueing, scoring and report writing. Generation includes padding, transfer and decoding. GPU memory is unmeasured on this CPU installation.

## Reading the measurements

Answer quality uses the exact notebook 04 normalization, token F1 and word-token LCS ROUGE-L implementations. Historical Kaggle M3 is shown separately from the baseline regenerated alongside the alternatives. Paired changes compare each alternative with the latter, per question. The 95% confidence intervals use 2,000 paired bootstrap resamples, seed 42; they are descriptive and have no multiple-comparison adjustment.

Document and gold-passage Hit@1/3 and MRR@3 describe a fixed top-three candidate pool, including for Top-1. Actual supplied-gold rates measure what reaches the generator. Gold truncation is conditional on including the gold passage; a strategy can have low truncation while omitting it entirely. Included-passage truncation has an analogous denominator. Omitted counts concern the configured retrieved set; Top-1 does not count ranks 2–3 as retrieved and omitted. Non-gold or lower-ranked passages are not automatically irrelevant. Evidence sufficiency requires inspecting actual text rather than reference-token overlap.

## Reproducibility and scope

The measured implementation is commit `b1489e77ac7573422cac5c66fcc7b806da0f9b5e`. Each run records SHA-256 fingerprints for code, splits, corpus, tokenizer and M2 weights, along with actual prompts, token IDs, selected source spans, generated predictions, metrics and timings. Reports are independently checked against their per-question predictions before the app displays them. Generate readable tables and complete case evidence with `python scripts/summarize_context_results.py`. The completed test prediction fingerprint is `b39302ad45c9758b4df4fb65c2fd85bc20de0fe6c7b94697c7b250b32d71c87b`.

Raw outputs stay in the ignored `experiments/m3_context_selection/` directory. The app loads completed reports at startup. Notebook 05 runs the same evaluation scripts on Kaggle, preserving its CUDA-enabled PyTorch; its GPU execution has not been tested here. A different runtime needs its own reproduced baseline and validation selection. Longer 768/1,024-token inputs and a corpus-wide chunk index were optional and remain unevaluated.

The test set has already been examined during project development. It is not an untouched external benchmark, and the corpus contains the held-out questions' source excerpts. Short QA-derived excerpts and high rank-1 accuracy may favor Top-1; these findings do not establish performance on the expanded corpus, full judgments, other jurisdictions or uncited real-world questions. Lexical answer scores do not establish legal correctness, and aggregate gains can coexist with individual regressions.

## Source changes

| Files | Purpose |
| --- | --- |
| `context_strategies.py` | Separate deterministic A–E context construction, budgets and source spans |
| `retrieval.py`, `inference.py` | Configurable depth and actual inference using the shared M2 instance |
| `evaluation.py`, `scripts/evaluate_context_strategies.py` | Original metrics, verified reports, validation selection and paired comparisons |
| `scripts/prepare_context_data.py` | Exact original split recovery and verification |
| `scripts/summarize_context_results.py` | Readable measured tables and complete case evidence |
| `context_views.py`, `app.py` | Advanced controls, actual contexts, comparisons and verified result views |
| `notebooks/05-m3-context-selection-ablation.ipynb` | Kaggle-compatible evaluation and export |
| `tests/test_context_*.py` | Strategy, evaluation integrity and UI regression checks |
| `README.md`, `docs/context_selection_*.md` | Audit, reproduction instructions, measured findings and analysis |

The final automated suite passed **82 tests**, including all 37 previous tests and a regression that rejects mixed validation/test runs in the dashboard. Real CPU inference was performed during the smoke and full studies. Nine final browser checks passed: live Top-1 and chunk generation, zero-score warnings, separate strategy comparison with baseline agreement, completed charts and qualitative analysis, and populated layouts at 360, 390, 768 and 1,440 pixels. No browser errors were recorded. Both the report code and quantitative/qualitative claims were reviewed; the identified notebook and dashboard-integrity issues were corrected.
