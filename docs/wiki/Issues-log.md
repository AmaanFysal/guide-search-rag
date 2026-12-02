# Engineering problems

[Home](Home.md)

The problems worth knowing about, roughly in the order they came up. Most were found by reading individual outputs rather than by a failing test.

## Ingestion

**1. Garbled PDF tables.** The PPE poster came out of text extraction as cell fragments in the wrong order, because plain extraction follows layout, not table structure. PyMuPDF's `find_tables()` with each row written as "Header: value" pairs fixed it.

**2. Page furniture in chunks.** Download cards, "Back to top" links and in-page contents lists were taking places in the top 5. Fixed with per-source `drop_selectors` and by skipping lists made only of `#anchor` links.

**3. Chunks starting with a newline.** A paragraph regex using a negative lookahead matched the newline at the start of a paragraph break. Replaced with a pattern for runs of non-empty lines; a test now guards it.

**4. A source that had moved.** The DHSC resource had been split into 14 chapters and its old URL redirected. Redirects are now treated as errors rather than followed.

## Labels

**5. A missing source, found by writing questions.** Two documents pointed to UKHSA ventilation guidance that was not in the corpus. Writing questions turned out to be a good audit of the corpus.

**6. A wrong assumption caught by the validator.** Two HSE pages have sections with the same title, assumed to be identical. A quote that failed to resolve showed they differ, and only one gives the 1500ppm threshold.

**7. Reference answers wider than their evidence.** LLM-drafted references used sentences next to their quotes, and in three cases stated things the guidance never says. Two review passes against the source corrected 28 questions before a human review.

## Retrieval

**8. Chunks that do not name their subject.** Two questions were missed by every retriever. One answer was a "Before you start" list on the outbreak reporting page that never uses the word "outbreak"; only the page title does. Indexing the title and heading with each chunk, then re-ranking, brought it to rank 1.

**9. Headers crowding table rows.** With headers, rows from one table share identical text and pushed each other out of the top 5. Re-ranking recovered them.

**10. Query decomposition made things worse at first.** Fusing the results of the original question and its sub-queries with RRF dropped R@5 from 0.919 to 0.817. Per-question diffs showed why: most questions came back as one reworded query, so fusing a question with a near copy of itself reshuffled good results, and RRF flattened the re-ranker's ordering. The second version decomposes only multi-part questions and takes results from each list in turn.

**11. Right document, wrong paragraph.** Decomposition then found more of the right documents while passage-level recall fell. A document-level metric made this visible: the guidance was retrieved, but a different paragraph from the one labelled.

## Answers and evaluation

**12. The model declines in words.** Only 2 of 8 out-of-scope questions got the exact `NOT_FOUND` reply; the rest explained that the guidance does not cover the question and gave related guidance. The refusal metric was changed to count either form, with the strict figure reported too.

**13. The judge saw less than the generator.** Claims like "CQC's guidance says..." were marked unsupported because the judge had the excerpt text but not the titles and dates the generator saw, and it misread citation markers. Giving it the same context moved faithfulness on the same answers from 0.976 to 0.996.

**14. Double rounding.** Results stored at 4 decimal places and shown at 3 rounded 11 figures the wrong way; 34/42 = 0.8095... appeared as 0.809. Summaries are now stored at full precision and every table is generated from them.

**15. Missing credentials raised a TypeError.** The Anthropic SDK raises `TypeError`, not an authentication error, when no API key exists at all, so the CLI crashed with a stack trace. That case is now caught and reported in the CLI, the UI and the API.

## Interface

**16. The previous screen lingering during loading.** In the Streamlit UI, the answer area inherited the slot of the example grid, so stale examples showed under the spinner until the run finished. Fixed by giving the grid its own permanent slot (details on [Interfaces](Interfaces.md)).
