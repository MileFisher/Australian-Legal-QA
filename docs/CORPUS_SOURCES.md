# Expanded corpus sources

This optional pilot adds source documents to the original retrieval corpus. It does not change the saved QA splits, checkpoints, notebooks or historical evaluation. Source text, downloaded files and generated indices remain local and are excluded from Git.

## Open Australian Legal Corpus

The [Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus), published by Isaacus, supplies 25 NSW primary legislation documents, 10 NSW decisions and 10 Commonwealth decisions. The downloader checks revision `ef45e3fec41a960919a31149eee6dab9aa39f725` and rejects truncated or missing rows. It selects the first rows within each jurisdiction/type filter. The dataset viewer is a partial export, so this selection cannot establish coverage of the complete dataset.

The [dataset licence and source notices](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus/blob/ef45e3fec41a960919a31149eee6dab9aa39f725/LICENCE.md) are saved as `SOURCE_LICENCE.md` with a checksum. The dataset collection is licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Individual sources retain their stated conditions. This application divides the supplied text into excerpts and adds retrieval metadata; it does not represent those excerpts as official versions or as court-authored answers.

NSW legislation attribution from the dataset snapshot: Sourced from the New South Wales Legislation website at 10 March 2025. For the latest information on New South Wales Government legislation please go to https://www.legislation.nsw.gov.au.

NSW decisions originate from NSW Caselaw; Commonwealth decisions retain their named court or tribunal and source URL. Decisions and excerpts remain attributable to those courts or tribunals. Application labels, retrieval rankings and generated answers are project additions. Consult the saved source notices for judicial-decision reuse conditions. The upstream snapshot date is separate from the date this project downloaded it.

## Federal Register of Legislation

The downloader separately retrieves the Fair Work Act 2009 and Privacy Act 1988 through the [Federal Register API](https://www.legislation.gov.au/help-and-resources/using-the-legislation-register/data-share-and-reuse). It obtains the current compilation reported at download time and fetches all primary DOCX volumes. Original files, compilation metadata, download URLs and SHA-256 checksums are preserved. Automated requests are spaced at least ten seconds apart.

The local snapshot downloaded on 28 November 2026 contains:

| Act | Compilation ID | Compilation start | DOCX volumes |
| --- | --- | --- | ---: |
| Fair Work Act 2009 | C2026C00355 | 7 July 2026 | 4 |
| Privacy Act 1988 | C2026C00227 | 4 June 2026 | 1 |

These identifiers describe this snapshot. A later explicit download can select later compilations. Their presence does not guarantee that every amendment or relevant legal rule is represented.

Based on content from the Federal Register of Legislation at 28 November 2026. For the latest information on Australian Government legislation please go to https://www.legislation.gov.au.

The [Register's terms of use](https://www.legislation.gov.au/terms-of-use) provide the applicable [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/), subject to stated exceptions. A copy of the terms is saved as `FEDERAL_REUSE_TERMS.html` and checksummed separately from the dataset licence. The DOCX files are converted to plain text, preserving paragraph boundaries and tabs, then split into source spans. Paragraphs styled as table-of-contents entries are excluded so their page numbers cannot be mistaken for provisions. Page headers, footers, layout and other Word formatting are not retained. The downloaded DOCX files remain complete. Compilation IDs and document dates are displayed with retrieved passages. The Register does not endorse this application.

## Integrity and scope

`data/expanded_sources/manifest.json` records source files, URLs, revision, licensing information and download time. `data/expanded/manifest.json` embeds that provenance and records the resulting corpus hash, original corpus hash, tokenizer hash, chunk settings and passage counts by jurisdiction and document type.

The original 1,696 rows retain their original text and order. Added passages contain only source text and bibliographic metadata. No QA questions, reference answers or generated answers enter the index. Chunk offsets refer to the extracted source text; displayed paragraph locations are extraction line numbers, not official legal paragraph numbers.

The pilot does not yet include the Residential Tenancies Act 2010 or Competition and Consumer Act 2010. Decisions mentioning those Acts are not substitutes for their legislative text. Use `scripts/evaluate_coverage.py` to inspect document presence, top-three retrieval and the actual token excerpts supplied to M3. Topic coverage, provision-level relevance and answer quality require separate evaluation before drawing broader conclusions.
