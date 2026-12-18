#!/usr/bin/env bash
# Thin host wrapper for Bash and Linux CI. No Python needed on the host.
set -euo pipefail
cd "$(dirname "$0")/.."
service=${1:-gpu}
if [[ "$service" != cpu && "$service" != gpu ]] ||
   [[ $# -gt 2 || ( $# -eq 2 && "$2" != --check-only ) ]]; then
    echo "Usage: bash scripts/verify.sh [cpu|gpu] [--check-only]" >&2
    exit 2
fi
docker version
docker compose version
engine=$(docker info --format '{{.OSType}}')
if [[ "$engine" != linux ]]; then
    echo "A Linux container engine is required." >&2
    exit 1
fi
export LAB_UID="${LAB_UID:-$(id -u)}" LAB_GID="${LAB_GID:-$(id -g)}"
docker compose config --quiet
if [[ "$service" == gpu ]]; then
    nvidia-smi --query-gpu=name,driver_version --format=csv
fi
echo "PASS: preflight ($service). Container execution not yet verified."
if [[ ${2:-} == --check-only ]]; then exit 0; fi
mkdir -p runs traces
docker compose build "$service"
docker compose run --rm -T "$service" verify
