# Context selection audit

Audit date: 28 November 2026. Starting commit: `c82d8778026aa3f645295f65dc9fbd29bccc6420`.

## Implementation and artifacts inspected

Reviewed the README, application, inference and retrieval modules, artifact preparation and live validation scripts, existing tests, notebooks 01–04, model configurations, saved predictions and all 441 retrieval-log rows. Both trained checkpoints are local T5-small models. M3 reuses the loaded M2 instance. The existing optional expanded corpus is a separate pilot; this ablation will use only the original 1,696-passage corpus.

`retrieval.build_rag_input()` reserves question/prompt tokens, two separators and EOS, distributes remaining tokens round-robin, and takes passage prefixes. It never considers the reference answer. BM25 indexes only citation and source text, uses unique query terms and stable corpus-order ties. An all-zero query still returns three rows; none of the 441 saved test retrieval scores is zero.

## Rechecked diagnostics

Gold passages were matched using both document ID and exact source text from the recovered test split, rather than trusting saved diagnostic columns.

| Diagnostic | Recomputed result |
| --- | ---: |
| Document Hit@1 | 145/147 (98.64%) |
| Gold passage Hit@1 | 145/147 (98.64%) |
| Gold passage Hit@3 | 147/147 (100%) |
| Gold passage MRR@3 | 0.9931972789 |
| Truncated gold passages | 137/147 (93.20%) |
| Fully included gold passages | 10/147 |
| Truncated retrieved passages | 416/441 (94.33%) |
| Mean allocated tokens, ranks 1/2/3 | 153.71 / 155.09 / 153.72 |
| Mean full tokens, ranks 1/2/3 | 286.99 / 297.20 / 302.07 |

The high hit rate coexists with extensive truncation. It does not establish that the supplied prefixes contain sufficient evidence or that generation uses the correct source. Saved M3 mean Token F1 is 55.8503926%, not a measure of legal correctness. The requested test IDs 54, 74, 84, 125 and 143 are present and refer respectively to case parties, agreement approval, consideration of evidence, decision delay and interim suppression orders. Their gold passages are all truncated. Causal error labels require examination of their actual contexts and alternative generated outputs.

## Split recovery

The sibling `legal_qa_output.zip` contains the EDA's `court_decisions.csv`, but no prepared splits. Applying notebook 01's jurisdiction and token-length filters and its two seeded group splits reconstructs 1,175 training, 146 validation and 147 test rows. Serialization with UTF-8 and LF newlines matches all M2 training hashes exactly:

| Split | SHA-256 |
| --- | --- |
| Train | `dfa093b7f68fdcf55ac900d68dd1b57a3607ea1e00e1c54c48a26ee609c5a54f` |
| Validation | `7da3697129c9435bb2f30ffa13c72bb4bc6a97d8aa9011e6f3ba280ac4a22711` |
| Test | `7cd13a38d574a1d869547a2bf30c2c3d563c635ad0816c12b8d6fc3080912afc` |

The recovery utility must verify these hashes before publishing files. Validation can therefore select configurations without substituting a dataset. The existing test set has already been inspected during development and is not an untouched external benchmark.

## Experimental constraints

Keep original artifacts and `build_rag_input()` unchanged. M3-A delegates to that function; alternatives live in a separate module. Hold corpus, checkpoint, tokenizer, 512-token input limit, BM25 settings, decoding parameters and notebook 04's normalization/F1/LCS implementation fixed. Score and time a newly generated baseline in the same run as alternatives, separately from historical Kaggle predictions. Store per-question input IDs, decoded context, source offsets, token allocations, output and timing so results can be inspected.

The current installation is CPU-only (`torch 2.12.0+cpu`; CUDA unavailable), whereas the saved training run used a Tesla T4 and PyTorch 2.11.0. Previous live checks already showed nonidentical generated strings. Longer inputs and GPU memory evaluation are deferred optional experiments. No strategy is recommended as superior before validation results exist.
