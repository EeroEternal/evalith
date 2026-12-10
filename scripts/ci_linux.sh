#!/usr/bin/env bash
set -euo pipefail

# Intranet Linux CI runner for evalith.
# Executes pytest + py_compile in-place on Linux, or dispatches to an intranet
# Linux host configured in ~/.config/evalith/ci_linux.env or ./.ci_linux.env.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUIET=0
for arg in "$@"; do
  if [[ "$arg" == "--quiet" ]]; then
    QUIET=1
  fi
done

if [[ "$(uname -s)" == "Linux" ]]; then
  cd "$REPO_ROOT"
  PYTHONPATH="$REPO_ROOT/src" python3 -m py_compile $(find src tests -name '*.py')
  if [[ "$QUIET" -eq 1 ]]; then
    PYTHONPATH="$REPO_ROOT/src" pytest -q
  else
    PYTHONPATH="$REPO_ROOT/src" pytest -v
  fi
  exit 0
fi

ENV_FILE=""
if [[ -f "$REPO_ROOT/.ci_linux.env" ]]; then
  ENV_FILE="$REPO_ROOT/.ci_linux.env"
elif [[ -f "$HOME/.config/evalith/ci_linux.env" ]]; then
  ENV_FILE="$HOME/.config/evalith/ci_linux.env"
fi

if [[ -z "$ENV_FILE" ]]; then
  echo "error: evalith CI must run on intranet Linux (configure ~/.config/evalith/ci_linux.env or run on Linux host)" >&2
  exit 2
fi

# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CI_LINUX_HOST:?CI_LINUX_HOST must be set in $ENV_FILE}"
CI_LINUX_USER="${CI_LINUX_USER:-root}"
CI_LINUX_PORT="${CI_LINUX_PORT:-22}"
CI_LINUX_REMOTE_DIR="${CI_LINUX_REMOTE_DIR:-/tmp/evalith_ci_run}"

SSH_CMD=(ssh -p "$CI_LINUX_PORT" -o StrictHostKeyChecking=no)
if [[ -n "${CI_LINUX_PASSWORD:-}" ]]; then
  export SSHPASS="$CI_LINUX_PASSWORD"
  SSH_CMD=(sshpass -e "${SSH_CMD[@]}")
fi

COPYFILE_DISABLE=1 tar -C "$REPO_ROOT" --exclude='.git' --exclude='__pycache__' --exclude='.pytest_cache' -czf - src tests pyproject.toml scripts \
  | "${SSH_CMD[@]}" "${CI_LINUX_USER}@${CI_LINUX_HOST}" "rm -rf '$CI_LINUX_REMOTE_DIR' && mkdir -p '$CI_LINUX_REMOTE_DIR' && tar -xzf - -C '$CI_LINUX_REMOTE_DIR'"

REMOTE_SCRIPT="set -euo pipefail; cd '$CI_LINUX_REMOTE_DIR'; PYTHONPATH='$CI_LINUX_REMOTE_DIR/src' python3 -m py_compile \$(find src tests -name '*.py'); PYTHONPATH='$CI_LINUX_REMOTE_DIR/src' pytest -q; rm -rf '$CI_LINUX_REMOTE_DIR'"
if [[ -n "${CI_LINUX_DOCKER_IMAGE:-}" ]]; then
  "${SSH_CMD[@]}" "${CI_LINUX_USER}@${CI_LINUX_HOST}" "docker run --rm -e CUDA_VISIBLE_DEVICES='' -v '$CI_LINUX_REMOTE_DIR:$CI_LINUX_REMOTE_DIR' --entrypoint bash '$CI_LINUX_DOCKER_IMAGE' -lc \"cd '$CI_LINUX_REMOTE_DIR' && PYTHONPATH='$CI_LINUX_REMOTE_DIR/src' python3 -m py_compile \\\$(find src tests -name '*.py') && PYTHONPATH='$CI_LINUX_REMOTE_DIR/src' pytest -q\" && rm -rf '$CI_LINUX_REMOTE_DIR'"
else
  "${SSH_CMD[@]}" "${CI_LINUX_USER}@${CI_LINUX_HOST}" "$REMOTE_SCRIPT"
fi
