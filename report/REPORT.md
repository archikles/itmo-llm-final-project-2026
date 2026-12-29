# Evaluation report

## Setup

- LLM: local `qwen2.5-coder-7b` via llama.cpp, context 16384
- Embeddings: `BAAI/bge-small-en-v1.5` via FastEmbed
- Retrieval: BM25 + dense vectors, reciprocal rank fusion, MiniLM reranker
- Judge: the same local chat model
- Only judge score `1.0` counts as a fully correct answer
- Numeric items with `answer_value` are graded deterministically

## Retrieval

Run on 60 labeled questions with hybrid retrieval and reranking.

| Metric | Value |
|---|---:|
| Hit Rate@5 | 0.633 |
| Recall@5 | 0.625 |
| Full Evidence Coverage@5 | 0.617 |
| Hit Rate@10 | 0.717 |
| Recall@10 | 0.703 |
| Full Evidence Coverage@10 | 0.683 |

The assignment guidelines are Hit Rate@5 >= 0.40 and Hit Rate@10 >= 0.50.
Both are met.

| Category | Hit@5 | Hit@10 | Full coverage@5 |
|---|---:|---:|---:|
| Text retrieval | 0.80 | 0.88 | 0.80 |
| Table retrieval | 0.80 | 0.80 | 0.80 |
| Numerical reasoning | 0.30 | 0.40 | 0.30 |
| Multi-document | 0.30 | 0.50 | 0.20 |

### Retrieval comparison

| Mode | Hit@5 | Hit@10 | Full coverage@5 |
|---|---:|---:|---:|
| Dense | 0.517 | 0.617 | 0.500 |
| Hybrid | 0.567 | 0.717 | 0.567 |
| Hybrid + rerank | 0.633 | 0.717 | 0.617 |

Reranking gives the best Hit@5. Hybrid search already matches rerank at Hit@10.

## End-to-end

Full agent run on all 63 questions.

| Metric | Value |
|---|---:|
| Answer Accuracy | 0.460 |
| Source Coverage | 0.508 |
| Context precision | 0.206 |
| Faithfulness overlap | 0.332 |
| Avg retrieval latency, s | 0.127 |
| Avg LLM latency, s | 14.013 |
| Avg end-to-end latency, s | 14.134 |
| Avg input tokens | 4249 |
| Avg output tokens | 311 |
| Avg total tokens | 4560 |

Target guideline: Answer Accuracy >= 0.70. This run is below that target.

| Category | Accuracy | E2E latency, s | LLM latency, s | Tokens | Source coverage |
|---|---:|---:|---:|---:|---:|
| Text retrieval | 0.80 | 10.68 | 10.60 | 3512 | 0.40 |
| Table retrieval | 0.33 | 12.06 | 11.91 | 5533 | 0.53 |
| Numerical reasoning | 0.00 | 19.01 | 18.85 | 5797 | 0.70 |
| Multi-document | 0.10 | 23.52 | 23.36 | 5397 | 0.55 |
| Out of scope | 1.00 | 5.69 | 5.68 | 1522 | n/a |

Average tool calls per question: `list_documents` 0.71, `search` 0.78,
`calculate` 0.32, `read_pages` 0.22.

29 answers scored 1.0, 4 scored 0.5, 30 scored 0.0.

## Full-document baseline

Five questions were answered by stuffing the two most relevant filings into
the prompt, truncated to 36k characters so the request fits the 16k context.

| Id | RAG score | RAG latency, s | RAG tokens | Full-doc latency, s | Full-doc input tokens |
|---|---:|---:|---:|---:|---:|
| Q01 | 1.0 | 10.59 | 6011 | 22.43 | 13801 |
| Q02 | 1.0 | 3.64 | 985 | 24.49 | 13221 |
| Q03 | 1.0 | 13.14 | 2589 | 0.53 | 13796 |
| Q04 | 0.5 | 28.23 | 5123 | 21.39 | 12127 |
| Q05 | 1.0 | 7.57 | 1142 | 21.23 | 12306 |

The full filings are about 190k-226k characters, so even a 16k window sees
only the beginning of each selected report. On this sample the truncated
full-document answers refused or missed the gold fact more often than RAG,
while using about 12k-14k input tokens. RAG stays cheaper and more accurate
when the needed page is not near the start of the filing.

## Inference optimization

Three questions were run twice: the default limits (`search_top_k=6`,
8 iterations, 12 tool calls) and a compact profile (`search_top_k=4`,
4 iterations, 6 tool calls). All six answers stayed correct on this sample.

| Config | Id | Latency, s | LLM calls | Tokens |
|---|---|---:|---:|---:|
| Baseline | Q02 | 3.82 | 1 | 985 |
| Compact | Q02 | 2.69 | 1 | 985 |
| Baseline | Q06 | 11.06 | 3 | 6389 |
| Compact | Q06 | 9.99 | 3 | 5394 |
| Baseline | Q42 | 27.60 | 2 | 9561 |
| Compact | Q42 | 26.06 | 2 | 7905 |

On these items the compact profile kept the same answers and reduced tokens
by about 15-17% when search ran. The default profile stays in `.env` because
harder multi-document questions still need the extra iterations.

## Error analysis

Text questions and out-of-scope refusals are the strongest part of the run.
The local 7B model often finds the right narrative page and writes a usable
answer.

The main failures are numeric:

- Table questions frequently pick the wrong period or the wrong statement
  line. Q31 asked for cash at July 29, 2023 and the model answered with the
  October 28, 2023 balance. Q33 returned `$11.8 million` instead of
  `$119.862 million`.
- Several table and numerical answers refuse even though retrieval found
  relevant pages. Source coverage on numerical questions is 0.70, but
  accuracy is 0.00, so the bottleneck is reading and calculating, not only
  search.
- Multi-document items need two or three filings and a derived figure.
  The model mixes quarterly and year-to-date values, for example M02 and M05.
- Q34 is a near miss: `$2,321.3 million` versus gold `2321.306` with
  tolerance `0.0005`.
- The 7B coder model still emits invalid `calculate` expressions such as
  `2022_cash_flow - 2023_cash_flow`. The tool now returns the error to the
  agent instead of aborting the turn.

Retrieval misses stay concentrated in numerical and multi-document questions.
Those items often need a specific statement page, not a similar page from
another quarter.

## Improvements

- Use a stronger instruction-following model for table reading and arithmetic.
- Add period-aware query rewriting and a second search pass restricted to
  statement pages.
- Keep the current hybrid+rerank retriever; it is the best of the three
  measured modes.
- Increase candidate depth for multi-document questions.
- Grade rounded million figures with a documented tolerance note when the
  filing itself is shown in thousands.
