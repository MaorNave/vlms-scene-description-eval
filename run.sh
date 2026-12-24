#!/usr/bin/env bash
# Single entry point. The host needs only Docker: the Python code runs in the app container.
set -euo pipefail
cd "$(dirname "$0")"

# config.yaml is the only place that pins the llama.cpp image; docker-compose.yml reads it from this variable.
LLAMA_IMAGE=$(sed -n 's/^  image: *\(ghcr[^ ]*\).*/\1/p' config.yaml)
export LLAMA_IMAGE

say() { printf '\n== %s\n' "$*"; }
run_python() { docker compose --progress quiet run --rm -T app python -m "$@"; }
run_named() { docker compose --progress quiet run --rm -T --name "$1" app python -m "${@:2}"; }   # one at a time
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

build() {
  say "Evaluation set: 10 scenes, 100 images, the ground truth of 50 frames"
  build_app --progress quiet
  run_python vlm_eval.build_set
}

smoke() {
  build_app --progress quiet
  start_server
  say "Smoke test: one structured frame call and one 10-image clip call per model"
  run_python pytest -q -m server tests
  say "Timing: the 5 development frames with both prompts, and the development clip, per model"
  run_python vlm_eval.smoke
}

infer() {
  build_app --progress quiet
  start_server
  say "Inference: every frame with two prompts, then every clip. A stopped run goes on where it stopped"
  run_named vlm-eval-infer vlm_eval.infer --stage "${1:-all}" "${@:2}"
}

evaluate() {
  build_app --progress quiet
  start_server   # for the embeddings of the clip answers
  say "The ground truth, fed in as an answer, has to score 100% (test 4)"
  run_python pytest -q tests/test_e2e_fake_vlm.py
  say "Metrics, tables and report"
  run_python vlm_eval.report
}

app() {
  build_app --progress quiet
  start_server   # for the live tab
  say "App: http://localhost:8501 (Ctrl-C stops it)"
  docker compose up app
}

tests() {
  say "Tests that need no server"
  build_app --progress quiet
  run_python pytest -q -m "not server" tests
}

stop() {
  say "Stop the llama.cpp server and the app"
  docker compose stop
}

clean() {
  say "Remove what this project created in Docker: containers, network, the models volume and both images"
  echo "The dataset, the cached answers and results/ stay. Afterwards, start again with ./run.sh setup."
  read -r -p "Remove them? [y/N] " answer || answer=""
  [[ $answer == [yY] ]] || { echo "Nothing removed."; return; }
  docker compose down --volumes --rmi all
  rm -f data/cache/server/models.ini   # a step that needs the server now asks for ./run.sh setup
}

case "${1:-}" in
  setup) setup ;;
  data) data ;;
  build) build ;;
  smoke) smoke ;;
  infer) infer "${@:2}" ;;
  eval) evaluate ;;
  all) setup; data; build; smoke; infer; evaluate ;;
  app) app ;;
  test) tests ;;
  stop) stop ;;
  clean) clean ;;
  *) echo "usage: ./run.sh setup | data | build | smoke | infer [frames|clips] | eval | all | app | test | stop | clean"
     exit 1 ;;
esac; exit   # on one line, so that bash reads nothing more from a script that was edited during a long run
