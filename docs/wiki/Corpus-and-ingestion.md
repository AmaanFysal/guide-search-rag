# Corpus and ingestion

[Home](Home.md)

## Sources

28 sources, about 85,000 words, all under the Open Government Licence v3.0.

| Group | Publisher | Sources | Format |
| --- | --- | --- | --- |
| IPC resource for adult social care (14 chapters) | UKHSA / DHSC | 14 | gov.uk HTML |
| Acute respiratory infection guidance, outbreak management, outbreak reporting | UKHSA | 3 | gov.uk HTML |
| PPE poster for acute respiratory infections | UKHSA | 1 | PDF |
| Safer visiting during outbreaks, understanding infection | UKHSA / DHSC | 2 | gov.uk HTML |
| Ventilation to reduce the spread of respiratory infections | UKHSA | 1 | gov.uk HTML |
| Ventilation in the workplace | HSE | 6 | HTML |
| IPC in care homes: inspection questions | CQC | 1 | HTML |

The DHSC resource was reorganised into 14 chapters on 28 October 2026, and its old URL now redirects. The fetcher treats a redirect as an error, so a future reorganisation shows up instead of quietly indexing the wrong page. An older 2013 care home resource, still online but marked "under review", is deliberately left out: indexing two generations of advice would let the system cite superseded guidance with confidence.

The HSE pages are about workplaces in general, not care homes. They are included because they are the only source of actual ventilation rates, such as 5 to 8 litres per second per person and the 1500ppm CO2 threshold. Questions that combine them with the UKHSA outbreak advice are the "multi-document" questions in the golden set.

## Fetching

```mermaid
flowchart LR
    M[manifest.yaml] --> K{source kind}
    K -->|govuk| G[gov.uk Content API<br/>JSON with body HTML<br/>and last-updated date]
    K -->|html, pdf| H[direct download]
    G --> L[data/raw + lock.json<br/>hash, fetch time, source date]
    H --> L
```

gov.uk pages come through the Content API, which returns clean body HTML with heading anchors and the publisher's last-updated date. Other pages use a CSS selector per source. Raw files and the lock are committed, so the index can be rebuilt exactly.

## Parsing

Each document becomes one canonical text plus a list of sections. A section has a heading path, an anchor (or PDF page) for citation links, and a character range into the text.

Table rows are written out with each cell labelled by its column header, so a row still makes sense once it is cut out into a chunk: `Activity: General cleaning duties... | Disposable apron: Only wear if risk assessment indicates...`. The one PDF, a UKHSA PPE poster, first came out of plain text extraction as a jumble of cell fragments, because extraction reads cells in layout order. PyMuPDF's table detection fixed it, and three golden questions now use rows from that table.

The first chunks were full of page furniture: gov.uk download cards with file sizes and translation lists, HSE "Back to top" links, and in-page contents lists made of `#anchor` links. None of it is wrong, but all of it competes for a place in the top 5. Each source kind now has `drop_selectors` and `drop_headings` in the manifest, and lists made only of anchor links are skipped.

## Chunking

| Strategy | Rule | Chunks | Words (min / median / max) |
| --- | --- | --- | --- |
| `fixed` | 300-word window, 50-word overlap | 348 | 52 / 300 / 300 |
| `section` | One chunk per heading section, long sections packed by paragraph up to 400 words, heading-only sections skipped | 746 | 5 / 80 / 400 |

Every chunk is a character range into its document, and `chunk.text == doc.text[start:end]` always holds. That is what lets one set of golden labels score both strategies.

One bug here is worth recording. Section chunks were coming out with a leading newline. The paragraph regex, `(?:(?!\n\n)[\s\S])+`, matched the newline that starts a paragraph break. Replacing it with `[^\n]+(?:\n[^\n]+)*` (runs of non-empty lines) fixed it, and a test now checks that no chunk starts with whitespace.

## Known gaps

- 74 section chunks are under 20 words, mostly glossary entries. Merging them with neighbours has not been evaluated.
- HSE pages show no last-updated date, so their date comes from the HTTP `Last-Modified` header.
