#!/usr/bin/env bash
# Single entry point. The host needs only Docker: the Python code runs in the app container.
set -euo pipefail
cd "$(dirname "$0")"

# config.yaml is the only place that pins the llama.cpp image; docker-compose.yml reads it from this variable.
LLAMA_IMAGE=$(sed -n 's/^  image: *\(ghcr[^ ]*\).*/\1/p' config.yaml)
export LLAMA_IMAGE

say() { printf '\n== %s\n' "$*"; }
run_python() { docker compose --progress quiet run --rm -T app python -m "$@"; }
build_app() { docker compose "$@" build app; }   # takes a second when the code did not change
start_server() {
  [ -f data/cache/server/models.ini ] || { echo "Run ./run.sh setup first." >&2; exit 1; }
  docker compose --progress quiet up -d --wait "$@" llama
}

setup() {
  say "Docker, and the image with the Python code"
  docker info >/dev/null 2>&1 || { echo "Docker is not running. Start it and try again." >&2; exit 1; }
  build_app --progress auto
  run_python vlm_eval.server machine
  say "Model files, in the Docker volume 'models'"
  run_python vlm_eval.download models
  say "llama.cpp server: start it with the flags of config.yaml and read them back"
  run_python vlm_eval.server preset
  start_server --force-recreate
  run_python vlm_eval.server check
}

data() {
  say "nuScenes v1.0-mini"
  build_app --progress quiet
  run_python vlm_eval.download data
}

smoke() {
  build_app --progress quiet
  start_server
  say "Smoke test: one structured frame call and one 10-image clip call per model"
  run_python pytest -q -m server tests
  say "Timing: the 5 development frames with both prompts, and the development clip, per model"
  run_python vlm_eval.smoke
}

tests() {
  say "Tests that need no server"
  build_app --progress quiet
  run_python pytest -q -m "not server" tests
}

case "${1:-}" in
  setup) setup ;;
  data) data ;;
  smoke) smoke ;;
  test) tests ;;
  *) echo "usage: ./run.sh setup | data | smoke | test"; exit 1 ;;
esac
