#!/usr/bin/env bash
# =============================================================================
# Restore an exported ISOQUANT migration bundle into running Docker containers
# (`isoquant-db` + `isoquant_local_data` volume) on a Cloud VPS or New Machine.
#
# Usage:
#   ./docker/import_bundle.sh ./docker_bundles/isoquant_bundle_YYYYMMDD_HHMMSS
# =============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <path_to_isoquant_bundle_dir>"
    exit 1
fi

BUNDLE_DIR="$(cd "$1" && pwd)"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${PROJECT_DIR}/.env.docker"

if [[ -f "${ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
fi

PGUSER_VAL="${PGUSER:-banknifty_app}"

echo "=== [1/3] Ensuring PostgreSQL container isoquant-db is running ==="
docker compose --env-file "${ENV_FILE}" up -d db
sleep 3

echo "=== [2/3] Restoring PostgreSQL dumps into isoquant-db ==="
shopt -s nullglob
for dump_file in "${BUNDLE_DIR}/pg_dumps/"*.dump; do
    db_name="$(basename "${dump_file}" .dump)"
    echo "  -> Restoring ${db_name}..."
    docker exec -i isoquant-db pg_restore \
        -U "${PGUSER_VAL}" \
        -d "${db_name}" \
        --clean --if-exists --no-owner --no-acl < "${dump_file}" || true
done

echo "=== [3/3] Restoring ~/.local/share/isoquant (SQLite stores + RL v2 models) ==="
TAR_FILE="${BUNDLE_DIR}/isoquant_local_data.tar.gz"
if [[ -f "${TAR_FILE}" ]]; then
    docker compose --env-file "${ENV_FILE}" run --rm --no-deps -T \
        --entrypoint bash web -c "tar -xzf - -C /home/manish/.local/share" < "${TAR_FILE}"
    echo "  -> Restored SQLite stores & RL models into container volume!"
else
    echo "  -> No isoquant_local_data.tar.gz found in bundle."
fi

echo ""
echo "IMPORT COMPLETE! Now start all services:"
echo "  docker compose --env-file .env.docker up -d"
