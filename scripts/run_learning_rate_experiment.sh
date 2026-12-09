#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
exec "${PYTHON_BIN:-python}" -u scripts/run_training_experiment.py learning_rate "$@"
