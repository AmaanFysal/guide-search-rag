# Golden set

[Home](Home.md)

50 questions in [data/golden/questions.yaml](../../data/golden/questions.yaml), written the way care home staff would ask them. The set was built before any retrieval code, because every later decision is measured against it.

| Type | Count | Example |
| --- | --- | --- |
| `lookup` | 24 | "Can we use portable fans in residents' rooms during a respiratory outbreak?" |
| `exact_term` | 7 | Questions hinging on NDIR, FFP3, 1500ppm, 10,000 ppm or SIGHT |
| `table` | 5 | PPE poster rows, staff exclusion periods |
| `multi_doc` | 6 | Ventilation during an outbreak: UKHSA outbreak advice plus HSE ventilation rates |
| `unanswerable` | 8 | Air changes per hour, Scottish visiting rules, Legionella testing frequency |

Each question has a short reference answer for judging answers, and one or more pieces of evidence for scoring retrieval and citations.

## Evidence as character ranges

A label like "the answer is in chunk 37" breaks as soon as the chunking changes, and comparing chunking strategies was one of the main things to measure. So each piece of evidence is a document plus a verbatim quote, resolved to a character range in the parsed text.

```mermaid
flowchart LR
    Q["doc + quote<br/>'Place them at head height...'"] --> R{found exactly once?}
    R -->|yes| RG["range [866, 959)"]
    R -->|no| E[validation error]
    RG --> REL{"chunk overlap at least half<br/>of the quote or of the chunk?"}
    REL -->|yes| Y[relevant]
    REL -->|no| N[not relevant]
```

Quotes are matched with whitespace collapsed, so line breaks in lists do not matter. The two-sided overlap rule handles both cases: a short quote inside a big chunk, and a long quote split across small chunks. Where the same fact appears in two places, such as a table row that repeats a paragraph, an `or:` list gives the alternatives and finding any one of them counts.

`guidesearch golden` fails if a quote does not resolve exactly once, a type rule is broken (for example a `multi_doc` question with evidence from only one document), or any evidence piece has no relevant chunk under some chunking strategy. The strictness paid off early: it caught a quote that appears twice on one page, and a wrong assumption that two HSE pages had identical "ventilation rate" sections. They do not; only one gives the 1500ppm threshold.

## Review

The questions were drafted by an LLM from the source text, which is the weakest point of the evaluation. The main failure was reference answers that said more than their evidence. In three cases the extra fact was not in the guidance at all: a stool sample to be "sent to the lab the same day", outbreak monitoring "for a further 5 days", and a dosing decision described as "a prescriber decision". The answer judge scores answers against the reference, so an invented reference fact penalises an answer for not inventing it too.

Two LLM review passes checked every reference sentence against the source and corrected 28 questions. Most corrections extended a quote over the adjacent sentence the reference relied on. Three reference answers were rewritten, one table quote (q22) was changed to include the cell that actually answers the question, and one question planned as unanswerable turned out to be answered in an appendix of the outbreak guidance.

Finally all 50 were reviewed by a person on a small review page showing each quote highlighted in its surrounding source text, next to the reference answer. All 50 were approved as corrected, and every question is marked `reviewed: true`.
