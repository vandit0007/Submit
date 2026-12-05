# Pinned Python 3.12 base image
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-deps --require-hashes -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY Makefile README.md SUBMISSION.md ./

CMD ["python3", "-m", "src.main"]
