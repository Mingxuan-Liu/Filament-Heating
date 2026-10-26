#!/bin/bash
# Usage: bash scripts/submit_apj_figures.sh [sbatch options] -- [pipeline arguments]
# Example: bash scripts/submit_apj_figures.sh --account=TG-PHY260428 -- --stage plot
set -Eeuo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
sbatch_args=()
while [[ $# -gt 0 && $1 != -- ]]; do
    sbatch_args+=("$1")
    shift
done
if [[ ${1:-} == -- ]]; then shift; fi

# Slurm opens logs before the batch script starts.
mkdir -p "$repo/logs"
cd -- "$repo"
printf 'Combined job log: %s/logs/apj_figs.JOBID.log\n' "$repo"
exec sbatch "${sbatch_args[@]}" --chdir="$repo" \
    --output="$repo/logs/apj_figs.%j.log" --error="$repo/logs/apj_figs.%j.log" \
    "$repo/scripts/apj_figures.sbatch" "$@"
