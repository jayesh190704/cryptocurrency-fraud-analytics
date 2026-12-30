# ---------------------------------------------------------------------------
# ChainTrace — Cryptocurrency Fraud Investigation Platform
# Production image: Gunicorn behind a slim Python base, running as a
# non-root user.  Configuration is supplied entirely through environment
# variables (see .env.example), so the same image runs on any cloud host.
# ---------------------------------------------------------------------------
# syntax=docker/dockerfile:1
FROM python:3.12-slim

# Deterministic, unbuffered logs and a clean build.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FLASK_APP=run.py \
    FLASK_ENV=production \
    PORT=8000 \
    WEB_CONCURRENCY=1 \
    WEB_THREADS=4 \
    TMPDIR=/tmp/chaintrace

WORKDIR /app

# Only curl is needed: pinned wheels for numpy/scipy/scikit-learn/reportlab
# already exist for this base image, so no compiler toolchain is required.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so this layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Drop privileges and prepare the writable data directories.
RUN groupadd --gid 10001 appuser \
    && useradd --create-home --uid 10001 --gid 10001 appuser \
    && mkdir -p instance trained_models reports datasets/raw datasets/processed \
        /data/datasets /data/trained_models /data/reports /tmp/chaintrace \
    && chown -R 10001:10001 /app /data /tmp/chaintrace
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/login" || exit 1

# Apply any pending migrations (additive only — never drops an existing
# database) and then serve through Gunicorn.
CMD ["sh", "-c", "flask db upgrade && exec gunicorn 'run:app' --bind 0.0.0.0:${PORT} --workers ${WEB_CONCURRENCY:-1} --threads ${WEB_THREADS:-4} --timeout 120 --access-logfile - --error-logfile -"]
