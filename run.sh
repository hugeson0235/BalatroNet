#!/usr/bin/env bash
# Run in the allocated Linux environment, with a compatible PyTorch environment active.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"

mode=${1:-check}
source_dir=${2:-resume}
py=${PYTHON:-python3}
if (( $# > 2 )) || [[ ! "$mode" =~ ^(check|cpu-check|start)$ ]]; then
    echo "Usage: bash run.sh [check|cpu-check|start] [checkpoint-directory]" >&2
    exit 2
fi
if [[ ! -s "$source_dir/large/resume.npz" || ! -s "$source_dir/checkpoint.txt" ]]; then
    echo "Missing Large checkpoint in $source_dir. No training started." >&2
    exit 1
fi
sha256sum --check --quiet SHA256SUMS
update=$(<"$source_dir/checkpoint.txt")
if [[ ! "$update" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid checkpoint marker in $source_dir" >&2
    exit 1
fi

export PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 OMP_NUM_THREADS=3
"$py" -c 'import sys
if sys.version_info < (3, 12):
    raise SystemExit("Activate CPython 3.12 or newer and set PYTHON to its executable.")'
if [[ "$mode" != start ]]; then
    exec "$py" -u scripts/check_large.py "$mode" "$source_dir"
fi

# Reserve this output atomically. Two starts from the same update cannot share a run.
out="runs/from-$update"
mkdir -p runs
if ! mkdir "$out"; then
    echo "Check $out before starting. To resume a stopped run, pass its directory." >&2
    exit 1
fi
trap 'rmdir "$out" 2>/dev/null || true' EXIT
echo "Training Large on CUDA. Output directory is $PWD/$out"
"$py" -u -m barlatro.pair --size large --device cuda --threads 3 --resume "$source_dir" \
    --curriculum-updates 32768 --checkpoint-every 16 --validation-games 0 --out "$out" \
    2>&1 | tee -a "$out.log"
