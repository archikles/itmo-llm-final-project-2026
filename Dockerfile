FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DATA_DIR=/app/data
ENV INDEX_DIR=/app/data/index
ENV CHECKPOINT_PATH=/app/data/checkpoints.sqlite

COPY pyproject.toml README.md ./
COPY finance_agent ./finance_agent
COPY data ./data
COPY report ./report
COPY tests ./tests

RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "finance_agent.app.app:app", "--host", "0.0.0.0", "--port", "8000"]
