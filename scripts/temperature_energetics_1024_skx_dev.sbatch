#!/bin/bash
#SBATCH --job-name=temperature-energetics
#SBATCH --account=TG-PHY250146
#SBATCH --partition=skx-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=02:00:00
#SBATCH --output=temperature_energetics.%j.log
#SBATCH --error=temperature_energetics.%j.log
# Submit from the repository root. TG-PHY250146 is this figure's account exception.
# Cells within bounded batches run on 48 Julia workers; HDF5 and rendering are serial.
# The two-hour limit is a ceiling, not a measured runtime.
set +u
set -Ee -o pipefail
TE_PHASE=bootstrap
TE_OWNS_OUTPUT=false
te_exit() {
    local rc=$?
    trap - EXIT
    if [[ $rc == 0 && $TE_PHASE != complete ]]; then rc=1; fi
    printf '[%s] job=%s phase=%s exit=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SLURM_JOB_ID:-unset}" "$TE_PHASE" "$rc"
    if [[ $TE_OWNS_OUTPUT == true && -n ${TE_OUTPUT:-} && -d ${TE_OUTPUT:-} ]]; then
        printf 'phase=%s\nexit=%s\n' "$TE_PHASE" "$rc" > "$TE_OUTPUT/job_exit.txt"
    fi
    exit "$rc"
}
trap te_exit EXIT
trap 'printf "ERROR phase=%s line=%s exit=%s\n" "$TE_PHASE" "$LINENO" "$?" >&2' ERR
[[ $# == 0 ]] || { echo 'This dedicated batch takes no arguments.' >&2; exit 2; }
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'Submit with sbatch; do not run on a login node.' >&2; exit 2; }
[[ ${SLURM_JOB_ACCOUNT:-} == TG-PHY250146 && ${SLURM_JOB_PARTITION:-} == skx-dev ]] || {
    echo 'Required allocation TG-PHY250146 and partition skx-dev.' >&2; exit 2;
}
[[ ${SLURM_JOB_NUM_NODES:-0} == 1 && ${SLURM_NTASKS:-0} == 1 && ${SLURM_CPUS_PER_TASK:-0} == 48 ]] || {
    echo 'This threaded job requires one node and one 48-CPU task.' >&2; exit 2;
}
cd "${SLURM_SUBMIT_DIR:?Submit from Reconnection-Analysis}"
readonly TE_REPO="$(pwd -P)"
[[ -f production/temperature_energetics_latest.jl && -f Manifest.toml ]] || {
    echo 'Submit from the analysis repository root.' >&2; exit 2;
}

TE_PHASE=environment
TE_ENV_FILE="${ENERGETICS_JULIA_ENV:-${HOME}/setup/julia_env.sh}"
[[ -f $TE_ENV_FILE ]] || { echo "Missing Julia setup: $TE_ENV_FILE" >&2; exit 2; }
source "$TE_ENV_FILE"
set -Eeuo pipefail
cd "$TE_REPO"
unset LD_LIBRARY_PATH LD_PRELOAD
export JULIA_NUM_THREADS=48 JULIA_NUM_GC_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULIA_PKG_PRECOMPILE_AUTO=0 JULIA_LOAD_PATH='@:@stdlib'
export RECON_MACHINE=stampede3
TE_JULIA="$(command -v "${JULIA_BIN:-${JULIA_EXE:-julia}}")" || {
    echo 'Julia not found; check the existing setup file or JULIA_BIN.' >&2; exit 127;
}
[[ -x /usr/bin/time ]] || { echo 'Missing /usr/bin/time for runtime/RSS measurements.' >&2; exit 2; }
command -v qlimits >/dev/null

TE_PHASE=output
TE_OUTPUT="${WORK:?WORK must identify retained storage}/temperature-energetics/1024_eta8e-4/latest-${SLURM_JOB_ID}"
mkdir -p "$(dirname -- "$TE_OUTPUT")"
mkdir "$TE_OUTPUT" || { echo "Refusing an existing campaign: $TE_OUTPUT" >&2; exit 2; }
TE_OWNS_OUTPUT=true
export APJ_CACHE_DIR="$TE_OUTPUT/cache" APJ_PREVIEW_DIR="$TE_OUTPUT/preview"
export APJ_FIG_DIR="${APJ_FIG_DIR:-$TE_REPO/../Paper/figures}"
mkdir "$TE_OUTPUT/provenance"
# BASH_SOURCE is Slurm's actual submitted/spooled script, not a later repo edit.
cp -- "${BASH_SOURCE[0]}" "$TE_OUTPUT/provenance/submitted.sbatch"
cp -- Project.toml Manifest.toml "$TE_OUTPUT/provenance/"
{
    printf 'UTC: %s\nHost: %s\nRepo: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname)" "$TE_REPO"
    printf 'Account: %s\nPartition: %s\nNodes: %s\nTasks: %s\nJulia threads: %s\n' "$SLURM_JOB_ACCOUNT" "$SLURM_JOB_PARTITION" "$SLURM_JOB_NUM_NODES" "$SLURM_NTASKS" "$JULIA_NUM_THREADS"
    printf 'Julia: %s\nData override: %s\nScratch: %s\n' "$TE_JULIA" "${RECON_DATA_ROOT:-unset}" "${SCRATCH:-unset}"
    "$TE_JULIA" --startup-file=no --version
    qlimits
    if type module >/dev/null 2>&1; then module list 2>&1; fi
    if command -v lscpu >/dev/null; then lscpu; fi
} > "$TE_OUTPUT/provenance/environment.txt"

TE_PHASE=latest-single-figure
printf 'Run: 1024_eta8e-4; latest saved HDF5 time only; no temporal averaging.\nFigure directory: %s\nCampaign records: %s\n' "$APJ_FIG_DIR" "$TE_OUTPUT"
# The heap hint encourages garbage collection; it does not cap RSS.
/usr/bin/time -v -o "$TE_OUTPUT/provenance/time.txt" \
    "$TE_JULIA" --startup-file=no --project="$TE_REPO" -t 48 --gcthreads=1 --heap-size-hint=8G \
    production/temperature_energetics_latest.jl --run 1024_eta8e-4 --expected-grid 1024 --batch-blocks 8 --force
[[ -s "$APJ_FIG_DIR/temperature_resolved_energetics.pdf" && \
   -s "$APJ_CACHE_DIR/1024_eta8e-4/temperature_energetics/latest_figure.toml" ]] || {
    echo 'Figure or completed provenance missing.' >&2; exit 1;
}
TE_PHASE=complete
printf 'COMPLETE: %s/temperature_resolved_energetics.pdf\n' "$APJ_FIG_DIR"
