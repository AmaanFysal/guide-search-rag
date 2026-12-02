# How GuideSearch was built: decisions and what went wrong

This is an account of the choices behind GuideSearch, in the order they were made, including the ones that did not work. The README has the results; this explains how they came about and how much weight they can bear.

## Starting point: what the project was really for

GuideSearch is a RAG engine over UK care home infection control and ventilation guidance: hybrid search, re-ranking, cited answers and an evaluation. It would have been easy to treat the evaluation as the last step and build a working chatbot first. I did it the other way round. The useful thing about this project is not that it can answer questions, since any RAG demo can, but that every design choice comes with a number saying whether it helped. That meant the golden question set and the metrics had to exist before any retrieval code did, and the chat UI came last.

## The corpus took more judgement than expected

Choosing sources sounded mechanical: UKHSA, DHSC, HSE and CQC guidance. In practice it involved three judgement calls.

First, the main DHSC infection control resource had been reorganised into 14 separate chapters on 28 October 2026, five weeks before this work started. The old single-page URL now redirects. I made the fetcher fail loudly on redirects rather than follow them, so a future reorganisation shows up as an error instead of quietly indexing the wrong page.

Second, there is an older 2013 care home infection control resource that is still online but marked "under review". I excluded it. Including two generations of the same advice would let the system cite superseded guidance with full confidence, and nothing in the evaluation would catch that.

Third, I missed a source at first. The UKHSA guidance on ventilation to reduce the spread of respiratory infections was not in the original list. I only found the gap while writing golden questions, when both the UKHSA outbreak guidance and the CQC page pointed to it. Writing questions turned out to be a good way of auditing the corpus.

The HSE ventilation pages were a deliberate stretch: they are written for workplaces in general, not care homes. They are included because nothing in the care-specific guidance gives actual ventilation rates. This is also why "multi-document" questions exist at all: a care home manager asking about ventilation during an outbreak needs the UKHSA outbreak advice and the HSE numbers together.

## Parsing: making each chunk stand on its own

Two decisions here mattered later.

Tables are written out row by row with each cell labelled by its column header, so a row reads "Activity: General cleaning duties... | Disposable apron: Only wear if...". Without the labels, a table row cut out into a chunk is a list of values with no meaning. The one PDF in the corpus, a UKHSA PPE poster, first came out of text extraction as garbled fragments; switching to PyMuPDF's table detection fixed it, and three golden questions use rows from that table as evidence.

Page furniture had to go. The first chunks contained gov.uk download cards (file sizes and lists of translations), HSE "Back to top" links and in-page contents lists. None of it is wrong, but all of it competes with real content for a place in the top 5.

## Labelling answers as character ranges

This was the decision that made the rest of the evaluation possible. The obvious way to label a golden question is "the answer is in chunk 37". That label breaks the moment you change how documents are chunked, and comparing chunking strategies was one of the main things I wanted to measure.

Instead, each piece of evidence is a document plus a verbatim quote, resolved to a character range in the parsed text. A chunk counts as relevant if it covers at least half of the quote, or the quote covers at least half of the chunk. The same 50 questions therefore score fixed windows, section chunks and any future chunking without relabelling.

The cost is strictness. A quote must appear exactly once in its document, and the validator rejects anything else. That caught real problems: a laundry instruction that appeared twice on one page, and my own assumption that two HSE pages had identical "ventilation rate" sections. They do not; only one mentions the 1500ppm threshold.

## The golden set: drafted by a model, so checked twice

All 50 questions were drafted by the same model that later answered them. That is the weakest point of the project, and most of the effort after the first evaluation went into limiting the damage.

The first draft had a clear pattern of error: reference answers that said more than their evidence. A reference would quote one sentence and then add a fact from the next paragraph, or from memory. In three cases the extra fact was not in the guidance at all. One stool sampling answer said samples should go "to the lab the same day", and one outbreak answer said to "keep monitoring for a further 5 days". Both sound plausible and neither is in the source. A third, on antiviral dosing, called it "a prescriber decision", which the guidance never says.

These errors matter in a specific way. The answer judge scores responses against the reference answer, so an invented fact in the reference becomes a fact the system is penalised for not inventing.

Two review passes, both checking every sentence against the source, corrected 28 questions. Most fixes extended a quote to cover the sentence the reference relied on. One question I had planned as "unanswerable", about reduced oseltamivir doses, turned out to be answered by an appendix of the outbreak guidance, so it became an ordinary question.

A model checking its own drafts is not an independent review, so the `reviewed` flag stayed false until I had been through the set myself. I read every question on a small review page that showed each quote in its surrounding source text, next to the corrected reference answer. The LLM passes had already made the corrections; I approved all 50 without further changes.

## Retrieval: what the measurements showed

I built the retrievers in layers so each one could be measured against the last: dense embeddings, then BM25, then the two fused with reciprocal rank fusion, then a cross-encoder re-ranker over the top 20.

Three results were not what I expected.

**Contextual headers did more than any model change.** Re-ranking the hybrid results on section chunks only moved recall at 5 from 0.810 to 0.833. Adding the document title and section heading to each chunk before indexing took it to 0.931. The clearest example is a chunk from the outbreak reporting page that starts "Before you start" and lists the details you need to hand. It never uses the word "outbreak", so neither BM25 nor the embeddings connect it to a question about reporting an outbreak. With the page title in front of it, the re-ranker puts it first.

**BM25 was not needed for exact terms.** Most RAG advice assumes keyword search is what finds codes and numbers such as FFP3, NDIR or 1500ppm. On this corpus dense retrieval alone found all seven exact-term questions. BM25 still earned its place in the final pipeline, but as a source of extra candidates for the re-ranker, and only on section chunks: on fixed windows the dense-only pipeline scored higher.

**Section chunks beat fixed windows in every configuration.** This was the expected result, but the margin was larger than I thought: 0.931 against 0.827 for the best pipeline on each.

## What failed: multi-document questions

Questions that need two or more documents never got good. Recall at 5 stayed around 0.6, against 0.98 for single-passage lookups. The cause was visible in the rankings: the top 5 fills up with chunks from whichever document matches best, and the second source never gets a slot.

I tried two fixes. A per-document cap (no more than two chunks from one document in the top 5) helped one question slightly. Query decomposition, where a model splits the question into separate searches, was more interesting. My first version merged the result lists with reciprocal rank fusion and made things worse overall (0.817 against 0.919 at the time). It flattened the re-ranker's ordering, and for most questions the model returned a single reworded query, so fusing the question with a near copy of itself just shuffled good results. A second version that only decomposes when there are several parts, and takes results from each list in turn, did better.

Splitting a question is a small job, so I moved it from Opus to Haiku. With the same prompt, Haiku split 40 of 42 questions, mostly into rephrasings of the same question. A firmer instruction that most questions are about one thing, with one short example of each case, brought that down to the three questions that genuinely ask two things. I made sure neither example was a golden question; my first attempt at the examples reused one word for word, which would have leaked the test into the prompt.

Even then, decomposition did not improve multi-document retrieval beyond what the cap alone does, though together they brought more of the right documents into the top 5 (from 74% to 90%). It often found the right guidance but a different paragraph from the one I had labelled. On the six multi-document questions, answer correctness moved from 0.750 to 0.833, which is one question. I kept both options available but out of the default pipeline. Six questions are too few to tell these options apart, so this remains unresolved rather than settled.

## Generation: the model declines in its own way

For answers I used Claude's Citations API rather than asking the model to write quotes itself. The API returns each citation as exact source text plus character offsets, which map straight back onto the same document ranges the golden labels use. Checking whether an answer cites the right evidence then needs no judge at all.

The system prompt told the model to reply with exactly `NOT_FOUND` when the excerpts do not answer the question. It did that for only 2 of the 8 out-of-scope questions. For the other six it explained that the guidance does not cover the question, then offered the closest related guidance. Asked about air changes per hour, it said the guidance gives no such figure and quoted the per-person fresh-air rates instead. That is arguably a better answer for a care home manager than a bare refusal, so I changed the metric rather than the prompt: refusal accuracy counts either form as declining, and the strict figure is reported alongside it.

Faithfulness ended up high: 47 of 48 answers had every claim supported by the passages they were given. The one exception is telling. When declining a question about ozone generators, the model added "check with your local Health Protection Team", which is reasonable advice that no passage contains. The failures are additions made out of helpfulness, not wrong facts.

I built the pipeline with Opus answering, then ran Sonnet 5.5 on the same 50 questions with Opus still judging. Sonnet matched Opus's correctness on every question, cited slightly more of the evidence, used the exact `NOT_FOUND` reply more often (5 of 8 against 2), and took 2.9 seconds instead of 5.0 at under half the cost. On this task the larger model buys nothing measurable, so Sonnet is now the default answer model and Opus stays as the judge.

## What failed in the evaluation itself

Three of my own mistakes changed the numbers and were found only by looking at individual results.

**The judge was given less context than the generator.** The first answer evaluation reported faithfulness of 0.976, with several claims marked unsupported. Reading them, most were statements like "CQC's guidance says..." or dates. The generator had seen each excerpt's title, publisher and date; the judge had only seen the text, so it could not verify any of these. It was also confused by citation markers that numbered sources rather than excerpts. After giving the judge the same context, the same answers scored 0.996.

**Double rounding.** Results were saved rounded to four decimal places and shown rounded to three. For 11 figures that rounded the wrong way: section hybrid recall at 5 is 34/42 = 0.8095..., stored as 0.8095 and shown as 0.809 instead of 0.810. A reviewer spotted the one figure; checking it showed the pattern across the files. Summaries are now stored at full precision.

**Cost and timing.** A full answer evaluation costs about $1.70 with Sonnet answering and $2.60 with Opus, and re-judging after the judge fix cost another $1.17. Search latency varied between runs on the same code, from 1.2 to 3.0 seconds per question, which is why the README gives a range rather than one number.

There is also a limit I could only partly address. When Opus judged its own answers, it could have favoured its own style. With Sonnet answering, the judging crosses models, and the scores came out almost the same, which suggests the bias was small; both are Claude models, though, so it is not a fully independent check. Citation recall, refusal counts and every retrieval metric avoid this because they involve no judge, which is part of why the character-range labelling was worth its cost.

## The interface, API and vector store

The chat UI was built after the evaluation was finished, so it could only show the pipeline, not change it. Its first version listed the same page title eight times for eight citations from one page, and quotes from bulleted lists in the guidance turned into lists with large gaps between items. While an answer was loading, the previous screen's example questions stayed visible, greyed out, under the spinner; that took three attempts to fix, because Streamlit keeps the previous screen's elements until a run completes and the answer area was inheriting the example grid's slot. A badge reading "Answered from 2 sections" also appeared on answers that were declining the question, and was reworded.

The FastAPI service exists so the pipeline can be used by something other than the chat page. pgvector is the path past in-memory search: at 750 chunks a NumPy dot product is plenty, but a larger corpus, or several app instances sharing one index, needs a database. I kept it optional and checked that it changes nothing: it returned exactly the same top 50 as the in-memory search for every golden question on every index. It uses an exact scan with no approximate index, so the results do not depend on index tuning.

## What the numbers can and cannot support

The final pipeline finds 93% of the needed evidence in its top 5, declines all eight out-of-scope questions, and almost never says anything its sources do not. Those results are real, but they rest on 50 questions that a model wrote and a person then reviewed, and the answers are judged in part by an LLM from the same model family. A one-question change moves recall at 5 by about 0.024, so small differences between configurations are noise. The clearest conclusions are the large effects: section chunks over fixed windows, and headers plus re-ranking over everything else. The multi-document weakness is just as clear, but how to fix it is still open.
