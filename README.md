# Australian Legal QA

An NLP final project comparing three question-answering systems on Australian legal data. The Gradio application runs saved checkpoints locally and displays the original Kaggle results alongside a controlled context-selection study.

| System | Training strategy | Live input |
| --- | --- | --- |
| M1 | T5-small architecture trained from random initialization | `question: [question]` |
| M2 | Pretrained T5-small fine-tuned on Australian legal QA | `question: [question]` |
| M3 | BM25 retrieval and the same loaded M2 checkpoint; no additional training | `question: [question] context: [passages]` |

**Academic research only. The generated answers are unreliable and are not legal advice. Retrieved passages are search results, not verified supporting citations.**

## Run locally

Use Python 3.12. Model weights, datasets and generated reports are excluded from Git. Before running the application, place the original Kaggle exports in `artifacts/m1.zip`, `artifacts/m2.zip` and `artifacts/m3.zip`.

M1 and M2 must contain their saved checkpoints and tokenizers in `best_model/`, together with training histories and configuration files. M3 must contain the corpus, evaluation files and configuration exported by notebook 04. Installing dependencies requires internet access; inference uses local files only.

Windows PowerShell:

```powershell
git clone https://github.com/MileFisher/Australian-Legal-QA.git
cd Australian-Legal-QA
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_artifacts.py
.\.venv\Scripts\python.exe app.py
```

Alternatively, activate the environment with `.\.venv\Scripts\Activate.ps1`, then run `python app.py`. Activation is optional; using the interpreter's full path avoids PowerShell execution-policy issues. On macOS/Linux use `python3 -m venv .venv`, then the interpreter at `.venv/bin/python` for the same commands.

Open the local address printed in the terminal, normally **http://127.0.0.1:7860**. The app binds to loopback and does not create a public share link. Stop it with Ctrl+C.

`python app.py` also prepares/verifies the artifacts automatically. Extraction rejects traversal paths and symlinks, stages new files in temporary directories, and never overwrites an existing extraction. Existing files must match their ZIP size and CRC. Original ZIPs and notebooks are never written. Restoring a changed extraction requires moving the affected `models/m1`, `models/m2` or `data/m3` folder aside and rerunning preparation with the original ZIP. A failed verification opens a disabled UI with the error instead of presenting unverified experiments.

Both checkpoints load once on the first valid request and are reused. M3 uses the **same Python model instance as M2**. CUDA is selected when `torch.cuda.is_available()` is true; otherwise CPU is used. A CUDA-capable PyTorch installation is required to use a GPU. The installed CPU wheel still runs the complete application.

To force CPU or adjust CPU threads:

```powershell
$env:LEGAL_QA_DEVICE = "cpu"
$env:LEGAL_QA_THREADS = "4"
.\.venv\Scripts\python.exe app.py
```

Four CPU threads are the default. Models use their original FP32 weights, evaluation mode and `torch.inference_mode()`. Requests share one generation lock and Gradio queue. Timings exclude initial loading and queue wait, and include tokenization and generation; M3 also includes retrieval. CUDA timing synchronizes the device. Timing values are observations, not benchmark comparisons with Kaggle.

## Interface

- **Legal Question Answering:** English question, examples, M3 answer, inference time and retrieved passage cards for the selected configuration. Each card shows rank, citation, score, original source URL, full source text, the actual decoded token excerpt supplied to the model, token counts and truncation status.
- **Model Comparison:** one shared question produces real M1, M2 and M3 answers, separate times, training descriptions and M3 passages.
- **Experimental Results:** original training/validation loss curves, selected checkpoints, answer metrics, retrieval diagnostics, five selected cases with references and saved answers, all 147 original predictions and limitations. This tab reads files; it never substitutes saved predictions into live callbacks.

Empty questions produce a clear message and clear previous output. Questions that cannot leave a token for each retrieved passage are rejected with a request to shorten them. A 10,000-character guard prevents excessively large input. Direct question-only inference follows the notebook's 512-token truncation and reports it; all-model comparison rejects an overlong RAG question before running any model. There are no reference-based scores for new questions.

## Expanded retrieval corpus

Choose **Expanded coverage (pilot)** in the corpus selector to search the additional sources. **Original experiment** remains the default, and the Experimental Results tab always shows the original evaluation. Switching clears previous answers and evidence. Both modes use the same loaded M2 checkpoint and the same BM25 and generation settings; no retraining is needed.

The local snapshot prepared on **28 November 2026** contains **11,304 passages / 1,737 documents**, including all 1,696 original passages unchanged and 47 added source documents:

| Added sources | Documents |
| --- | ---: |
| NSW primary legislation from Open Australian Legal Corpus | 25 |
| Full NSW decisions from that corpus | 10 |
| Full Commonwealth decisions from that corpus | 10 |
| Fair Work Act 2009 and Privacy Act 1988, from the Federal Register | 2 |

The dataset viewer provides a **partial export**. The first documents in that export are a bounded pilot selection, not a representative or complete collection. The two Federal Acts are fetched separately, including every DOCX volume of the selected compilation. Other jurisdictions, many topics, and later legal changes remain coverage gaps. Source details and attribution are in [docs/CORPUS_SOURCES.md](docs/CORPUS_SOURCES.md).

After preparing the original artifacts, download and build the optional corpus once:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_expanded_corpus.py --download
.\.venv\Scripts\python.exe scripts/evaluate_coverage.py
```

The downloader saves raw source responses, original DOCX files, extracted documents, terms and SHA-256 checksums under `data/expanded_sources/`. The builder writes `data/expanded/indexed_corpus.csv` and its manifest. Both directories and generated reports are excluded from Git. Downloading is explicit; inference never contacts these sources. The pinned dataset revision must match the viewer response or preparation stops. The Federal compilation IDs and dates are recorded when fetched.

Added text is split into verbatim spans of at most **150 M2 tokenizer tokens**, with a nominal **20-token overlap** and a preference for paragraph boundaries. Duplicate text within a document is skipped. Word table-of-contents entries are excluded from Federal legislation extraction to avoid retrieving page numbers as provisions. Source URLs, document dates, versions and extraction locations accompany each passage. Extraction paragraph numbers are not official legal paragraph or section numbers. Original excerpts retain their original size and order.

Existing snapshots are never overwritten. An offline rebuild from the saved sources can target a new directory:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_expanded_corpus.py --output data/expanded_rebuilt
```

For a fresh download, use new `--sources` and `--output` directories. Inspect the resulting manifest, stop the app, move the existing `data/expanded` aside, and place the selected build at `data/expanded`; then restart. A loaded index is cached for the lifetime of the app. Corpus, baseline and tokenizer hashes are checked before expanded retrieval is enabled.

The six development probes in `evaluation/coverage_questions.json` cover employment, privacy, tenancy and consumer law. In this snapshot, the original corpus contains **0 of the 4 distinct target Acts**; the expanded corpus contains **2 of 4**. The target Act appears in the top three passages for **4 of 6 questions** in expanded mode, compared with **0 of 6** in original mode. These are document-presence diagnostics, not answer accuracy or verified passage relevance. For example, the correction question retrieves credit-reporting provisions rather than the requested general privacy principle. Tenancy and consumer legislation remain absent. The report preserves supplied excerpts for review and does not recalculate historical metrics.

## Context selection study

The original M3 input builder remains available as **M3-A**. The QA tab's **Advanced retrieval configuration** adds four alternatives; the Model Comparison tab also has a separate **Compare Context Strategies** action. All use the same loaded M2 model and real inference. The original three-model comparison retains M3-A.

| Configuration | Context construction |
| --- | --- |
| M3-A | Original top-three round-robin allocation and passage prefixes |
| M3-B | Top passage only, using the available context budget |
| M3-C | Allocate by rank; omit passages receiving no tokens and their separators |
| M3-D | Rank weights, with unused capacity redistributed deterministically |
| M3-E | BM25-ranked chunks from the retrieved passages, with overlapping token spans removed |

The main experiment fixes the original corpus, M2 checkpoint, tokenizer, BM25 parameters, input limit of 512 tokens and original decoding settings. M3-D gives each participating passage one token, then distributes the remaining capacity proportionally using largest remainders and rank-order ties. Its default weights are 70/20/10, with 60/30/10 and 80/15/5 also evaluated. M3-E prefers paragraph boundaries, uses original token coordinates and records both token and character offsets. Chunk BM25 uses source text only. The UI identifies omitted passages, selected spans, actual decoded model input and all-zero retrieval scores. Such scores do not change the baseline's original ordering.

The audit is in [docs/context_selection_audit.md](docs/context_selection_audit.md). It independently confirms that 137 of 147 original gold passages were truncated, despite a 100% gold-passage Hit@3. This motivates context experiments without establishing that any alternative will improve answer quality.

The completed CPU study ran **1,460 validation predictions** and **735 test predictions**. Validation selected **M3-B (Top-1)**. On all 147 test questions, it achieved **66.2381% Token F1**, compared with **55.2961%** for the baseline reproduced in the same environment: **+10.9420 percentage points**, with a paired 95% bootstrap interval of **7.8844–14.0919**. It improved 89 questions, worsened 36 and left 22 unchanged. Historical Kaggle M3 remains separately reported at 55.8504%.

| Test configuration | Exact Match (%) | Token F1 (%) | ROUGE-L F1 (%) |
| --- | ---: | ---: | ---: |
| Reproduced M3-A | 0.6803 | 55.2961 | 49.7189 |
| M3-B, Top-1 | 1.3605 | 66.2381 | 61.7437 |
| M3-C, depth 2 | 1.3605 | 64.4321 | 59.8886 |
| M3-D, 80/15/5 | 1.3605 | 64.2736 | 59.8837 |
| M3-E, 200/30 | 0.6803 | 61.1869 | 56.5085 |

Top-1 is the recommended experimental setting for the original corpus; M3-A remains available for baseline reproduction. See the [full results and charts](docs/context_selection_results.md) and [seven-case error analysis](docs/context_selection_qualitative.md). The review includes all five requested cases plus chunk recovery and regression examples. In case 84, Top-1 reverses a negative statement despite complete correct evidence, so aggregate gains do not establish answer correctness. These results do not evaluate the expanded corpus.

Recover the exact original splits from the EDA export, whose default location is beside the repository:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_context_data.py --archive "..\legal_qa_output.zip"
```

Alternatively supply `--prepared PATH` containing the original `train.csv`, `validation.csv` and `test.csv`. Recovery verifies all three SHA-256 hashes against M2's saved training configuration before publishing anything to `data/context_splits/`. A different split is rejected, never silently substituted.

Run a short validation-only smoke check, then the full study:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_context_strategies.py --stage smoke --device cpu
.\.venv\Scripts\python.exe scripts/evaluate_context_strategies.py --stage all --device cpu
```

The predeclared validation grid contains M3-A, M3-B, rank priority at depths two and three, three rank-weight settings, and chunk size/overlap pairs 200/30, 225/40 and 250/50. All ten configurations run on all **146 validation questions**. Selection maximizes validation Token F1, then Exact Match, then ROUGE-L; remaining ties follow the grid order. The pipeline then evaluates M3-A and one selected configuration from each alternative family on all **147 test questions**. A smoke run cannot select configurations. The existing test set has already been examined during development and is not an untouched external benchmark.

Use `--stage validation` and `--stage test` to run phases separately. The test stage requires a completed, matching validation report. Use `--resume` after an interruption; it checks input, source-code, configuration and runtime identity and skips already recorded generations. If any of these have changed, choose a new `--output-root` instead. Do not edit a run's manifest to bypass the check. Completion is published only after charts and case packets have been written.

Outputs are written under `experiments/m3_context_selection/`, separately from the original artifacts and excluded from Git:

- `validation/` and `test/`: `plan.json`, per-question `predictions.jsonl`, calculated `results.json`, and answer-quality, token-allocation, truncation, latency and paired-change charts.
- `selection.json`: validation-selected configurations, recommendation and validation-report fingerprint.
- `test/qualitative_cases.json`: IDs 54, 74, 84, 125 and 143, with references, historical M2/M3 predictions, new predictions, exact input IDs, source spans and allocations.

After a full run, `python scripts/summarize_context_results.py` renders `comparison.md` and `test/qualitative_details.md` from the verified measurements. The latter contains complete inputs and outputs for the five requested cases and two additional examples: chunk recovery (ID 12) and regression despite sufficient context (ID 14). Use `--case-ids` to inspect other evaluated questions. Causal explanations still require inspection of that evidence.

Answer metrics use notebook 04's original normalization, token F1 and word-token LCS ROUGE-L implementations. All percentages and paired changes are calculated from actual generated predictions. Hit@1/3 and MRR@3 describe the fixed top-three BM25 diagnostic pool; configured retrieval depth and supplied-gold metrics are reported separately. Gold truncation is conditional on supplying a gold passage; omitted passages are counted separately. Non-gold and lower-ranked passages are not automatically irrelevant. Paired bootstrap intervals use 2,000 resamples with seed 42.

Latency is measured for the instrumented pipeline at batch size one, with a common warm-up and deterministic rotation of configuration order. It excludes loading, queueing, scoring and report writing. Context construction includes source-offset bookkeeping; M3-A additionally calls the unchanged compatibility builder, so this is not a benchmark of an optimized standalone allocator. Generation includes padding, device transfer and decoding. GPU timing synchronizes the device; peak allocated memory includes loaded models and is `null` on CPU. Longer 768/1,024-token inputs are not evaluated or enabled.

For GPU execution, use `--device cuda` with a CUDA-enabled PyTorch installation, or run [notebook 05](notebooks/05-m3-context-selection-ablation.ipynb) on Kaggle. The notebook preserves Kaggle's CUDA PyTorch, invokes the same scripts and exports the complete experiment directory. It includes no training or external LLM calls. CPU generation is supported, but the full grid can take substantial time. A restarted Gradio app loads only verified reports; missing or invalid reports are labelled **Not evaluated**. Validation and test must have matching provenance and selected configurations, including when importing a Kaggle run. A qualitative narrative is shown only when it matches the exact prediction-file fingerprint.

## Semantic, completeness and grounding evaluation

The saved-answer extension scores all **2,636 benchmark predictions** without repeating QA inference. With the recorded BGE-small BERTScore configuration, M3-B leads validation (F1 **0.81709**) and scores **0.81761** on test versus **0.75820** for reproduced M3-A. This supports retaining the original validation-selected strategy, but does not establish completeness or legal accuracy.

The Results tab separates lexical, semantic, completeness and grounding panels, including evaluated sample sizes. Factual Correctness is excluded as requested. Completeness, faithfulness and evidence sufficiency remain **Not evaluated** because no judge is configured; independent manual comparisons are also unavailable. A blinded, structured evaluator adapter and 156-record review packet are prepared for optional use.

See [evaluation methods, commands, measured results and limitations](docs/answer_quality_evaluation.md), [numeric summaries](docs/answer_quality_summary.csv), and [the seven-case semantic comparison](docs/answer_quality_cases.csv). Optional dependencies are in `requirements-evaluation.txt`; raw QA/evaluator outputs stay excluded from Git. Existing experiment files and model checkpoints are unchanged.

## Reproduction details

The retrieval and input builder are ports of notebook 04, cells 6 and 8:

- Corpus: **1,696 passages, 1,690 unique documents**, loaded in the original CSV order. The app indexes **only `citation + ' ' + source_text`**.
- Tokenization: Unicode `\w+` terms after lowercasing; repeated query words count once, as in the notebook's `set(terms(query))`.
- BM25: `k1=1.5`, `b=0.75`, positive logarithmic IDF; NumPy stable descending sort preserves corpus-order ties. No third-party BM25 implementation is substituted.
- Retrieve top **3**. Reserve prefix, ` | ` separator and EOS tokens from the **512-token** input budget, then allocate source-token prefixes round-robin, redistributing unused space from short passages.
- Construct model input directly from those token IDs. The displayed excerpts are decoded from the actual selected IDs; they are not retokenized or silently substituted.
- Generate at most **192** new tokens, **4** beams, `early_stopping=True`, `do_sample=False`. M1 and M2 tokenizers are loaded locally and checked for identical tokenizer JSON, matching notebook 04.
- Hugging Face loading uses local directories and `local_files_only=True`; offline/telemetry flags are set. There is no training code, downloaded replacement model, or prediction cache.

The notebook's set iteration can cause insignificant floating-point score differences between Python processes. Tests compare scores with a numerical tolerance while requiring identical ranks and token allocations.

## Original results and provenance

Values below come directly from `m3.zip/answer_metrics.csv`; all are percentages on the 147-question test set:

| System | Exact Match | Token F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: |
| M1 | 0.0000 | 14.1629 | 12.6580 |
| M2 | 0.0000 | 47.1986 | 44.2204 |
| M3 | 0.6803 | 55.8504 | 50.5328 |

Saved retrieval diagnostics (0–1): document Hit@3 **1.0**, exact gold-passage Hit@3 **1.0**, gold-passage MRR@3 **0.9931972789**. These results are on QA-derived legal excerpts, not a full independent judgment collection.

Both saved best checkpoints are **epoch 5**. Archive validation losses are **5.222584131829608 (M1)** and **1.5489894437663971 (M2)**.

**Source discrepancy:** notebook 03's displayed final M2 losses are approximately training **1.5730**, validation **1.5486**. The supplied M2 archive records training **1.5710974331249827**, validation **1.5489894437663971**. The dashboard uses the archive alongside its checkpoint and labels this discrepancy; no notebook or original result was corrected. The archive's recorded training environment is Transformers **5.20.2**, PyTorch **2.11.0+cu130**, Tesla T4. Local runtime versions and any live-output differences are recorded separately.

The original five-case artifact is a deliberately selected analysis template. Any blank `manual_error_cause` or `manual_analysis` is displayed as unfilled; the app does not invent an analysis. The “gold passage missing” category may be labeled as a fallback because the saved retrieval hit rate is 100%. The completed context-selection review is a separate artifact displayed in the new study section.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/validate_live.py --device cpu
```

The tests load the actual checkpoints on CPU, verify shared M2 reuse, compare all **147** saved retrieval rankings and all **441** passage allocations, and compare selected prompts directly with extracted function definitions from notebook 04. They also check tie behavior, repeated terms, token-budget redistribution, input errors, model-loading failures, concurrent first loads, archive safety, escaped evidence HTML and UI structure. Generation-routing tests use test doubles to inspect the exact model arguments; `validate_live.py` separately performs actual generation.

The live validator runs all three systems on test IDs **0, 1, 2** plus two custom questions. It writes original/live prediction comparisons to `reports/live_validation.json`. Generated reports are excluded from Git. This checks output reproducibility without recalculating the original evaluation. Use `--test-ids 3 4 5` or `--output PATH` for another sample.

Local verification used Python **3.12.0**, PyTorch **2.12.0+cpu**, Transformers **5.20.2** and tokenizers **0.23.1**.

- **82 automated tests passed**, preserving all 37 previous tests. New checks cover A–E strategies, all original prompt IDs, displayed evidence, metric parity, validation-only selection, interrupted-run recovery, report integrity, mismatched validation/test runs and UI routing. Both real checkpoints load on CPU with 60,506,624 parameters each, and all M3 strategies reuse M2.
- **147/147 retrieval rankings and 441/441 passage excerpts, token counts and truncation flags match** the original logs. All 147 complete M3-A prompt token sequences also match notebook 04's function.
- Actual single-question generation matched **4/9 saved outputs** for test IDs 0–2:

| Test ID | M1 exact match to saved output | M2 | M3 |
| --- | --- | --- | --- |
| 0 | Yes | No | No |
| 1 | Yes | Yes | No |
| 2 | No | Yes | No |

These compare generated strings with saved predictions, not with reference answers. Both custom questions generated outputs from all three systems; empty and overlong questions were rejected.

Some differences are wording changes; others include repetitive M1 output or a different M3 answer. Live outputs are displayed as generated.

A diagnostic using the original batch size of eight on test IDs 0–7 matched **11/24 outputs**: M1 **2/8**, M2 **5/8**, M3 **4/8**. Matching the batch size therefore does not resolve all discrepancies. CPU versus Tesla T4 kernels, PyTorch version and numerical differences are possible contributors, but the cause is **not established**. M3's export does not record a generator-weight hash, so the exact checkpoint identity across exported runs cannot independently be proven. Original metrics remain unchanged; this app does not claim bit-for-bit generation reproduction. To repeat the diagnostic:

```powershell
.\.venv\Scripts\python.exe scripts/validate_live.py --device cpu --notebook-batch-check --output reports/batch_validation.json
```

The final interface passed **nine live browser checks**: actual Top-1 and chunk generation, zero-score warnings, separate context comparison, baseline agreement with the original three-model comparison, completed metrics and qualitative analysis, and populated layouts at widths of 360, 390, 768 and 1,440 pixels. No browser errors were recorded. CUDA execution has not been tested locally.

## Files

```text
app.py                        Gradio tabs, read-only experiment views, passage display
inference.py                  One local engine, two checkpoints, actual generation
retrieval.py                  Original BM25 and round-robin token allocation
corpus.py                     Optional corpus construction and integrity checks
context_strategies.py         Baseline wrapper and alternative context algorithms
evaluation.py                 Verified split loading, original metrics and paired analysis
context_views.py              Read-only context experiment views
config.py                     Fixed paths and experimental constants
scripts/prepare_artifacts.py  Safe, repeatable extraction and verification
scripts/validate_live.py      Separate real-inference reproduction report
scripts/prepare_expanded_corpus.py  Explicit source download and offline corpus build
scripts/evaluate_coverage.py  Separate corpus coverage and retrieval diagnostics
scripts/prepare_context_data.py  Verified recovery of the original dataset splits
scripts/evaluate_context_strategies.py  Validation selection and controlled test evaluation
scripts/summarize_context_results.py  Verified tables and readable case evidence
evaluation/                   Development probes without reference answers
docs/CORPUS_SOURCES.md         Source selection, versions and attribution
tests/                        Retrieval, inference, extraction and UI checks
models/m1/                    Extracted M1 checkpoint and training files (ignored)
models/m2/                    Extracted M2 checkpoint and training files (ignored)
data/m3/                      Extracted corpus and historical results (ignored)
data/expanded_sources/        Raw source snapshot and checksums (ignored)
data/expanded/                Optional corpus and version manifest (ignored)
artifacts/                    Original ZIPs (untouched, ignored)
notebooks/                    Original notebooks (untouched)
notebooks/05-m3-context-selection-ablation.ipynb  Kaggle evaluation driver
experiments/                  New predictions, measurements and charts (ignored)
```

## Limitations

The original corpus covers NSW and Commonwealth court decisions and consists of annotated excerpts rather than full judgments. The expanded pilot adds full source documents but remains a small, dated selection. Both contain source passages associated with held-out questions; no test questions or answers are indexed. Retrieval performance can therefore be optimistic. Truncation can remove the relevant answer even when retrieval succeeds. The small training set and models can produce repetition, incorrect conclusions and invented statements. Normalized Exact Match, Token F1 and the notebook's word-token ROUGE-L F1 variant measure lexical overlap, not legal correctness. M1 has no saved split hashes, and five selected cases cannot establish general performance. CPU/GPU kernels, batch size and library versions can affect beam-search output. GPU execution requires separate verification on a CUDA machine.
