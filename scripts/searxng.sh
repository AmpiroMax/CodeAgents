#!/usr/bin/env bash
# Local SearXNG for web_search: scripts/searxng.sh up|down|status|logs
#
#   up      create deploy/searxng/.env (secret key) if missing, start the
#           container, wait until it answers, run a test query
#   down    stop and remove the container
#   status  container state and a JSON test query in English and Russian
#   logs    follow the container log
#
# SEARXNG_PORT (default 8080) changes the host port; then also set
# [web] searxng_url = "http://127.0.0.1:<port>" in config/local.toml.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPLOY_DIR="$ROOT_DIR/deploy/searxng"
ENV_FILE="$DEPLOY_DIR/.env"
PORT="${SEARXNG_PORT:-8080}"
BASE_URL="http://127.0.0.1:$PORT"

DOCKER="$(command -v docker || true)"
if [[ -z "$DOCKER" && -x /usr/local/bin/docker ]]; then
    DOCKER=/usr/local/bin/docker
fi

die() {
    echo "searxng: $*" >&2
    exit 1
}

need_docker() {
    [[ -n "$DOCKER" ]] || die "docker not found; install Docker Desktop (https://www.docker.com/products/docker-desktop/)"
    "$DOCKER" info >/dev/null 2>&1 || die "the Docker daemon is not running; start Docker Desktop and retry"
}

compose() {
    "$DOCKER" compose --project-directory "$DEPLOY_DIR" -f "$DEPLOY_DIR/docker-compose.yml" "$@"
}

ensure_env() {
    if [[ ! -f "$ENV_FILE" ]]; then
        local secret
        secret="$(openssl rand -hex 32 2>/dev/null || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
        umask 077
        printf 'SEARXNG_SECRET=%s\n' "$secret" >"$ENV_FILE"
        echo "searxng: wrote a new secret key to ${ENV_FILE#"$ROOT_DIR"/}"
    fi
}

healthy() {
    curl -fsS -m 3 "$BASE_URL/healthz" >/dev/null 2>&1
}

# Prints "<n> results" for a JSON query, or fails.
probe() {
    local query="$1" body
    body="$(curl -fsS -m 20 -G --data-urlencode "q=$query" --data-urlencode "format=json" "$BASE_URL/search")" || return 1
    if command -v python3 >/dev/null 2>&1; then
        printf '%s' "$body" | python3 -c 'import json, sys; d = json.load(sys.stdin); print(len(d.get("results", [])), "results; unresponsive engines:", [e[0] for e in d.get("unresponsive_engines", [])] or "none")'
    else
        printf '%s results\n' "$(printf '%s' "$body" | grep -o '"url"' | wc -l | tr -d ' ')"
    fi
}

report_queries() {
    local query
    for query in "python virtual environment" "новости робототехники"; do
        printf '  %-28s ' "\"$query\":"
        probe "$query" || echo "FAILED (is the json format enabled in settings.yml?)"
    done
}

cmd_up() {
    need_docker
    ensure_env
    compose up -d
    printf 'searxng: waiting for %s ' "$BASE_URL"
    for _ in $(seq 1 30); do
        if healthy; then
            echo "up"
            report_queries
            return 0
        fi
        printf '.'
        sleep 1
    done
    echo
    die "no answer after 30 s; see: scripts/searxng.sh logs"
}

cmd_down() {
    need_docker
    compose down
}

cmd_status() {
    if [[ -n "$DOCKER" ]] && "$DOCKER" info >/dev/null 2>&1; then
        local state
        state="$("$DOCKER" inspect -f '{{.State.Status}}' codeagents-searxng 2>/dev/null || echo "absent")"
        echo "container: $state"
    else
        echo "container: unknown (Docker daemon not running)"
    fi
    if healthy; then
        echo "endpoint:  $BASE_URL answers"
        report_queries
    else
        echo "endpoint:  $BASE_URL does not answer (web_search falls back to keyed providers and Jina)"
        return 1
    fi
}

case "${1:-}" in
    up) cmd_up ;;
    down) cmd_down ;;
    status) cmd_status ;;
    logs) need_docker; compose logs -f --tail 100 ;;
    *)
        echo "usage: $0 up|down|status|logs" >&2
        exit 2
        ;;
esac
