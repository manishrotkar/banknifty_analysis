#!/usr/bin/env bash
# =============================================================================
# Export ALL ISOQUANT PostgreSQL databases + ~/.local/share/isoquant (models &
# SQLite stores) into a single portable migration bundle for Cloud / New PC.
#
# Usage:
#   cd /home/manish/trading_project/banknifty_analysis
#   ./docker/export_bundle.sh
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${PROJECT_DIR}/docker_bundles/isoquant_bundle_${STAMP}"
mkdir -p "${OUT_DIR}/pg_dumps"

# Load PG credentials from .env if present
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${PROJECT_DIR}/.env"
    set +a
fi

export PGHOST="${PGHOST:-127.0.0.1}"
export PGPORT="${PGPORT:-5432}"
export PGUSER="${PGUSER:-banknifty_app}"

DBS=(
    "${PGDATABASE:-banknifty_analysis}"
    "${OPTIONS_PGDATABASE:-isoquant_options}"
    "${PREDICTION_PGDATABASE:-isoquant_prediction}"
    "${RL_PGDATABASE:-isoquant_rl}"
    "${HISTORICAL_OPTIONS_PGDATABASE:-isoquant_historical_options}"
    "${BACKTEST_PGDATABASE:-isoquant_backtest}"
)

echo "=== [1/2] Dumping PostgreSQL databases from ${PGHOST}:${PGPORT} ==="
for db in "${DBS[@]}"; do
    if psql -d "$db" -c "SELECT 1;" >/dev/null 2>&1; then
        echo "  -> Dumping ${db}..."
        pg_dump -Fc --no-owner --no-acl -d "$db" -f "${OUT_DIR}/pg_dumps/${db}.dump"
    else
        echo "  -> Skipping ${db} (not created yet on source host)"
    fi
done

echo "=== [2/2] Archiving ~/.local/share/isoquant (SQLite DBs + 118 RL v2 models) ==="
LOCAL_DATA="${HOME}/.local/share/isoquant"
if [[ -d "${LOCAL_DATA}" ]]; then
    tar -czf "${OUT_DIR}/isoquant_local_data.tar.gz" -C "${HOME}/.local/share" isoquant
    echo "  -> Saved ${OUT_DIR}/isoquant_local_data.tar.gz"
else
    echo "  -> WARNING: ${LOCAL_DATA} not found."
fi

echo ""
echo "EXPORT COMPLETE!"
du -sh "${OUT_DIR}" "${OUT_DIR}"/*
echo ""
echo "Copy this folder to your new machine / cloud VPS:"
echo "  scp -r ${OUT_DIR} user@YOUR_CLOUD_IP:~/banknifty_analysis/docker_bundles/"
