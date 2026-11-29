FROM python:3.12-slim AS runtime-deps

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p azcall \
    && touch azcall/__init__.py \
    && pip install --default-timeout=120 --retries 10 . \
    && rm -rf azcall

RUN useradd --create-home --uid 10001 azcall \
    && mkdir -p /data /models \
    && chown -R azcall:azcall /app /data

FROM runtime-deps AS runtime
COPY azcall ./azcall
RUN pip install --no-deps .
USER azcall

EXPOSE 8080
CMD ["azcall-api"]

FROM runtime-deps AS sortformer-worker-deps
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=120 --retries 10 \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.8.0+cpu" \
    && pip install --default-timeout=120 --retries 10 \
        "nemo_toolkit[asr]==3.0.0"

FROM sortformer-worker-deps AS sortformer-worker
COPY azcall ./azcall
RUN pip install --no-deps .
USER azcall
CMD ["azcall-worker"]
