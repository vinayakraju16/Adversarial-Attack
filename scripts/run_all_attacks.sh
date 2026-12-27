#!/usr/bin/env bash
# Run the 12 core word-level attacks against every enabled target.
#   bash scripts/run_all_attacks.sh            # 200 examples (config default)
#   bash scripts/run_all_attacks.sh 50         # smaller run
# Works locally (Git Bash, uses .venv) or on a server with ~/.venvs/advnlp.
# Finished examples are skipped on rerun, so it is safe to restart after a crash.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -x .venv/Scripts/python ]]; then PY=.venv/Scripts/python
elif [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
elif [[ -f "${HOME}/.venvs/advnlp/bin/activate" ]]; then source "${HOME}/.venvs/advnlp/bin/activate"; PY=python
else PY=python; fi

ATTACKS=(textfooler textbugger bertattack bae pwws a2t clare genetic faster_genetic pso hotflip deepwordbug)
N_ARGS=()
[[ $# -ge 1 ]] && N_ARGS=(--n "$1")

status=0
"${PY}" run.py --attack "${ATTACKS[@]}" "${N_ARGS[@]}" || status=$?
"${PY}" codes/06_results_analysis.py
exit "${status}"
