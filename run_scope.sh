#!/usr/bin/env bash
set -euo pipefail
SCOPE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCOPE_PYTHON="${SCOPE_PYTHON:-/personal_fast_storage/miniconda3/envs/scope/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  train) SCOPE_ENTRY=scope_train.py ;;
  test) SCOPE_ENTRY=scope_test.py ;;
  evaluate) SCOPE_ENTRY=scope_evaluate.py ;;
  sim) SCOPE_ENTRY=sim.py ;;
  *) echo 'Usage: bash run_scope.sh {train|test|evaluate|sim} [arguments]' >&2; exit 2 ;;
esac
shift
exec "$SCOPE_PYTHON" -u "$SCOPE_ROOT/trainer/scope/$SCOPE_ENTRY" "$@"
