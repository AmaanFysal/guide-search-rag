# Generation

[Home](Home.md)

The top 5 chunks go to Claude as separate plain-text documents with citations enabled. Each document's title is `document title > heading path`, and its context gives the publisher and last-updated date. The system prompt limits answers to the excerpts:

> Do not add facts from your own knowledge, even when you are confident they are correct: a reader must be able to check every statement against the cited guidance.

It also asks the model to answer the part of a question the excerpts cover and say which part they do not, and to reply with exactly `NOT_FOUND` when they do not answer the question at all.

## Why the Citations API

The alternative is asking the model to quote its sources in the text. The Citations API instead returns each citation as the exact source text plus character offsets into the document it came from. Adding the chunk's start position turns that into a range in the original document, which is the same form the golden labels use. Whether an answer cites the right evidence can then be measured directly, with no judge involved. Cited text also does not count toward output tokens.

## How the model behaves

**It declines in words.** With Opus answering, only 2 of the 8 out-of-scope questions got the exact `NOT_FOUND` reply. For the other six the model said the guidance does not cover the question and then gave the closest related guidance. Asked about air changes per hour, it said there is no such figure and quoted the per-person fresh-air rates. That is arguably more useful to a care home manager than a bare refusal, so the evaluation counts it as declining (see [Evaluation](Evaluation.md)). The behaviour is not deterministic: the same question returned `NOT_FOUND` in one run and a written decline in another.

**Its errors are additions, not wrong facts.** With Opus answering, 47 of 48 judged answers had every claim supported by the passages they were given. The exception added "check with your local Health Protection Team" to a correct decline, which is sensible advice that no passage contains. No cited statement was found to be unsupported.

**It stays within what was retrieved.** When retrieval missed one source of a multi-document question, the answer covered what it had and said what was missing. Asked about ventilation during an outbreak with only visiting guidance retrieved, it answered about visiting and said wider ventilation measures were not in the excerpts.

## Model choice

Answers use Claude Sonnet 5.5 at medium effort, about 4,400 input and 400 output tokens per question. The pipeline was built with Opus 5.5 answering; Sonnet then ran on all 50 questions with Opus judging both. It matched Opus's correctness on every question, cited slightly more of the evidence (0.911 against 0.895), and took 2.9 seconds instead of 5.0 at $0.013 per question instead of $0.029. It also used the exact `NOT_FOUND` reply more consistently (5 of 8 out-of-scope questions). Its one unsupported claim was an inference: that staff should stay off if their symptoms are worse than mild.

Query decomposition, an optional retrieval step, only has to split a question into a few search queries, so it uses Claude Haiku 5.5.
