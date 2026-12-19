# =============================================================================
# ISOQUANT Production Dockerfile (Python 3.12 + CPU-only PyTorch + Django/Gunicorn)
# Build context: /home/manish/trading_project/banknifty_analysis
# =============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Kolkata \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System runtime libraries (PostgreSQL client libs, timezone data, healthcheck curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tzdata \
        libpq5 \
        curl \
        ca-certificates \
    && ln -snf /usr/share/zoneinfo/Asia/Kolkata /etc/localtime \
    && echo "Asia/Kolkata" > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

# Create matching non-root user `manish` with HOME=/home/manish so all existing
# PostgreSQL RLTrainingRun.artifact_path entries (/home/manish/.local/share/isoquant/...)
# resolve natively inside Docker with ZERO database path changes!
RUN useradd -m -u 1000 -s /bin/bash manish \
    && mkdir -p /home/manish/.local/share/isoquant \
                /home/manish/trading_project/auth \
                /app/logs \
                /app/webapp/logs \
    && chown -R manish:manish /home/manish /app

WORKDIR /app

# 1. Install Python dependencies (CPU-only PyTorch keeps image compact & cloud-friendly)
COPY requirements.docker.txt /app/requirements.docker.txt
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu \
       -r /app/requirements.docker.txt

# 2. Copy application source code (secrets/backups/venv/logs excluded by .dockerignore)
COPY --chown=manish:manish configs /app/configs
COPY --chown=manish:manish src /app/src
COPY --chown=manish:manish vendor /app/vendor
COPY --chown=manish:manish webapp /app/webapp
COPY --chown=manish:manish docker /app/docker

RUN chmod +x /app/docker/entrypoint.sh /app/docker/export_bundle.sh /app/docker/import_bundle.sh 2>/dev/null || true

# 3. Collect Django static files for WhiteNoise/Gunicorn
RUN mkdir -p /app/webapp/staticfiles && chown -R manish:manish /app/webapp/staticfiles
USER manish
ENV HOME=/home/manish

WORKDIR /app/webapp

# Run collectstatic with dummy PG env vars (does not connect to DB during build)
RUN PGDATABASE=build PGUSER=build PGPASSWORD=build \
    python manage.py collectstatic --noinput

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=8s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/overview/ > /dev/null || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["web"]
