# CPU-only production image for the waste segregation assistant.
# Build:  docker build -t waste-sorter .
# Run:    docker run --rm -p 7860:7860 waste-sorter
# Then open http://localhost:7860 and check http://localhost:7860/healthz

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    GRADIO_ANALYTICS_ENABLED=False \
    PYTHONPATH=/app/src \
    PORT=7860

WORKDIR /app

# libgomp is required by TensorFlow's CPU kernels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt .
RUN pip install --upgrade pip && pip install -r requirements-prod.txt

COPY src ./src
COPY model ./model
COPY assets ./assets

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=4); sys.exit(0 if r.status==200 else 1)"

# One worker: TensorFlow keeps the model in memory, and a CPU box serves
# better with concurrency inside the app than with duplicated processes.
CMD ["sh", "-c", "uvicorn serve:api --host 0.0.0.0 --port ${PORT} --workers 1"]
