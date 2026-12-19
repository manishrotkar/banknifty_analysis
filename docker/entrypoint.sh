#!/usr/bin/env bash
set -euo pipefail

cd /app/webapp

MODE="${1:-web}"

wait_for_postgres() {
    echo "[entrypoint] Waiting for PostgreSQL at ${PGHOST:-db}:${PGPORT:-5432}..."
    python - <<'PY'
import os, sys, time
import psycopg

host = os.environ.get("PGHOST", "db")
port = int(os.environ.get("PGPORT", "5432"))
user = os.environ.get("PGUSER", "banknifty_app")
password = os.environ.get("PGPASSWORD", "")
dbname = os.environ.get("PGDATABASE", "banknifty_analysis")

for attempt in range(1, 31):
    try:
        with psycopg.connect(host=host, port=port, user=user, password=password, dbname=dbname, connect_timeout=3):
            print(f"[entrypoint] PostgreSQL reachable on attempt {attempt}.")
            sys.exit(0)
    except Exception as exc:
        print(f"[entrypoint] Waiting for PostgreSQL ({attempt}/30): {exc}")
        time.sleep(2)
print("[entrypoint] ERROR: PostgreSQL did not become reachable in time.", file=sys.stderr)
sys.exit(1)
PY
}

if [[ "${ISOQUANT_SKIP_DB_WAIT:-0}" != "1" ]]; then
    wait_for_postgres
fi

if [[ "${ISOQUANT_AUTO_MIGRATE:-0}" == "1" ]]; then
    echo "[entrypoint] Running Django migrations across configured databases..."
    python manage.py migrate --noinput || true
    python manage.py migrate --database=options --noinput || true
    python manage.py migrate --database=prediction --noinput || true
    python manage.py migrate --database=rl --noinput || true
    python manage.py migrate --database=historical_options --noinput || true
fi

case "$MODE" in
    web)
        WORKERS="${GUNICORN_WORKERS:-3}"
        THREADS="${GUNICORN_THREADS:-4}"
        TIMEOUT="${GUNICORN_TIMEOUT:-120}"
        echo "[entrypoint] Starting ISOQUANT Gunicorn (workers=$WORKERS, threads=$THREADS, port=8000)..."
        exec gunicorn isoquant_django.wsgi:application \
            --bind 0.0.0.0:8000 \
            --workers "$WORKERS" \
            --threads "$THREADS" \
            --timeout "$TIMEOUT" \
            --access-logfile - \
            --error-logfile -
        ;;
    scheduler)
        echo "[entrypoint] Starting ISOQUANT IST Market Scheduler..."
        exec python /app/docker/scheduler.py
        ;;
    *)
        exec "$@"
        ;;
esac
