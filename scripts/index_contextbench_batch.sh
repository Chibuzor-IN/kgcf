#!/usr/bin/env bash
# Index ContextBench commits with Sherpa, one process per commit, in batches.
# Usage: scripts/index_contextbench_batch.sh <offset> <limit> [static|summarise|all] [repo-prefix]
# Commits are taken in date order (data/contextbench/django_commits_by_date.json).
# static: skips commits already statically indexed; summarise/all: skips commits
# whose graph already exists. Stops on the first failure.
set -uo pipefail

OFFSET=${1:?offset}
LIMIT=${2:?limit}
STAGE=${3:-static}
PREFIX=${4:-django-django-}
KGCF=$(cd "$(dirname "$0")/.." && pwd)
SHERPA_DIR=${SHERPA_DIR:-$HOME/Desktop/sherpa}
LOGS=$KGCF/data/contextbench/logs
mkdir -p "$LOGS"

source "$SHERPA_DIR/.venv/bin/activate"  # provides CLAUDE_API_KEY
export SHERPA_LSP_TIMEOUT=${SHERPA_LSP_TIMEOUT:-30}
export SHERPA_LLM_CACHE=${SHERPA_LLM_CACHE:-$KGCF/data/contextbench/llm_cache.sqlite3}

mapfile -t IDS < <(python3 -c "
import json, os
by_date = '$KGCF/data/contextbench/django_commits_by_date.json'
ids = [i for i in json.load(open(by_date)) if i.startswith('$PREFIX')] if os.path.exists(by_date) else \
      sorted(r['id'] for r in json.load(open('$KGCF/data/sherpa/repos.json')) if r['id'].startswith('$PREFIX'))
print('\n'.join(ids[$OFFSET:$OFFSET + $LIMIT]))
")

for id in "${IDS[@]}"; do
  if [ "$STAGE" != static ] && [ -f "$KGCF/data/graphs/$id/sherpa.json" ]; then
    echo "skip $id (graph exists)"
    continue
  fi
  echo "$STAGE $id"
  LOG="$LOGS/$id.$STAGE.log"
  if ! (cd "$KGCF" && /usr/bin/time -v python scripts/index_sherpa_repo.py "$id" --stage "$STAGE") > "$LOG" 2>&1; then
    echo "FAILED $id (see $LOG)"
    exit 1
  fi
  grep -E "^Wrote|static index done|GAVE UP|Maximum resident|Elapsed" "$LOG"
done
