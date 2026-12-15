#!/usr/bin/env bash

set -Eeuo pipefail

export DOCKER_HOST=unix:///var/run/docker.sock
export ICNAI_ENV_FILE=/opt/icnai/config/.env

APP_DIR=/opt/icnai/app

: "${DTOS_NPM_TOKEN:?Missing DTOS_NPM_TOKEN}"
: "${DTOS_NPM_EMAIL:?Missing DTOS_NPM_EMAIL}"

test -s "$ICNAI_ENV_FILE"

if [ "${BITBUCKET_BRANCH:-}" != "main" ]; then
  echo "Production deployment requires main branch"
  exit 1
fi

exec 9>/opt/icnai/deploy.lock
flock -n 9 || {
  echo "Another deployment is running"
  exit 1
}

echo "=== Preparing application ==="

# Extract into an empty directory; never overlay deleted source files.
RELEASE_DIR=$(mktemp -d /opt/icnai/release.XXXXXXXX)
trap 'rm -rf -- "$RELEASE_DIR"' EXIT
git archive HEAD | tar -x -C "$RELEASE_DIR"
BACKUP_DIR="${APP_DIR}.previous.$(date +%s)"
if [ -e "$APP_DIR" ]; then mv -- "$APP_DIR" "$BACKUP_DIR"; fi
if ! mv -- "$RELEASE_DIR" "$APP_DIR"; then
  if [ -e "$BACKUP_DIR" ]; then mv -- "$BACKUP_DIR" "$APP_DIR"; fi
  exit 1
fi
trap - EXIT
cd "$APP_DIR"

compose() {
  docker compose \
    --project-name icnai \
    --env-file "$ICNAI_ENV_FILE" \
    --profile local-llm "$@"
}

echo "=== Validating configuration ==="

compose config --quiet

echo "=== Building images ==="

compose build backend worker frontend

echo "=== Starting infrastructure ==="

compose up -d --no-recreate --wait \
  db redis ollama

echo "=== Checking Ollama models ==="

compose exec -T ollama ollama show \
  nomic-embed-text:latest >/dev/null

compose exec -T ollama ollama show \
  qwen3:4b-instruct-2507-q4_K_M >/dev/null

compose exec -T ollama ollama show \
  qwen3.5:4b-q4_K_M >/dev/null

echo "=== Running Prisma migrations ==="

compose run --rm --no-deps backend \
  pnpm exec prisma migrate deploy

echo "=== Deploying TypeGraph schema ==="

compose run --rm --no-deps backend \
  node dist/src/scripts/deploy-typegraph.js

echo "=== Starting application ==="

compose up -d --no-build --wait \
  --wait-timeout 240 \
  backend worker frontend

echo "=== Application health ==="

curl --fail --silent --show-error \
  http://127.0.0.1:8080/health

compose ps

echo "=== Deployment completed ==="