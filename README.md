# Financial Research Agent

Internal assistant for Ulta Beauty quarterly reports. The system answers
questions from five Form 10-Q PDFs, cites document pages, keeps independent
dialogues and refuses when the corpus does not contain the answer.

## Architecture

- `finance_agent/core/` — LangGraph agent, tools, prompts and SQLite memory.
- `finance_agent/rag/` — PDF parsing, table-aware chunking, hybrid retrieval.
- `finance_agent/evaluation/` — retrieval metrics, numeric grading, LLM judge.
- `finance_agent/app/` — FastAPI backend and browser chat.
- `data/` — filings, catalog and benchmark.
- `report/` — evaluation script and result artifacts.

The agent uses four tools: `search`, `read_pages`, `calculate`, `list_documents`.
Retrieval combines BM25, dense FastEmbed vectors, reciprocal rank fusion and a
cross-encoder reranker. Dialogues are isolated by `user_id` and `thread_id` and
survive process restarts through SQLite checkpoints.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Set `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL` in `.env`. A local
llama.cpp server works if it exposes an OpenAI-compatible `/v1` endpoint.
The current local profile is:

```bash
LLM_MODEL=qwen2.5-coder-7b
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_API_KEY=local
```

The first start downloads the local embedding and reranker models and builds
`data/index/`. Inside Docker, point `LLM_BASE_URL` at
`http://host.docker.internal:8080/v1` when the model stays on the host.

## Run locally

```bash
uvicorn finance_agent.app.app:app --reload --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

The API listens on port 8000. Compose overrides `LLM_BASE_URL` to
`http://host.docker.internal:8080/v1`, so the container can reach a model
running on the host. PDF sources open through
`/documents/{doc_id}/pdf#page=N`.

## Evaluation

Retrieval does not need an LLM key. End-to-end scoring does.

```bash
python report/run_evaluation.py --skip-e2e --compare-retrieval
python report/run_evaluation.py --compare-retrieval
```

Useful flags:

- `--skip-e2e` — retrieval metrics only.
- `--compare-retrieval` — dense vs hybrid vs hybrid+rerank.
- `--skip-full-document` — skip the full-filing baseline sample.

Artifacts are written to `report/`.

## Tests

```bash
pytest -q
ruff check finance_agent tests report
```

## Technical choices

- OpenAI-compatible chat API through `langchain-openai`.
- Local ONNX embeddings and reranking through FastEmbed.
- Table-aware chunks stored separately from narrative text.
- Duplicate search queries and repeated chunks are dropped within a turn.
- Numeric benchmark items with `answer_value` are graded deterministically.
- Text, mixed and out-of-scope answers are graded by an LLM judge; only score
  `1.0` counts as correct.
- Timeouts and retries are configured for the chat client.
- Request, LLM and tool metrics are written to logs and `GET /metrics`.

## Evaluation snapshot

Local `qwen2.5-coder-7b` with a 16k context:

- Hit Rate@5: 0.633
- Hit Rate@10: 0.717
- Answer Accuracy: 0.460
- Source Coverage: 0.508

Details are in `report/REPORT.md`.

## Demo

Screenshots of the five required UI scenarios are in `report/demo/`:

1. `demo-01-simple-sources.png` — Q1 2023 diluted EPS with source links.
2. `demo-02-multi-doc-calc.png` — Q1 2023 vs Q1 2024 diluted EPS difference.
3. `demo-03-follow-up.png` — basic EPS follow-up that uses dialogue history.
4. `demo-04-new-chat.png` — a new chat that does not reuse the previous quarter.
5. `demo-05-out-of-scope.png` — fiscal 2025 refusal.
