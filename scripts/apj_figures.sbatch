#!/bin/bash
# Submit from the repository root via scripts/submit_apj_figures.sh.
# Arguments after -- are forwarded to production/make_all.jl.
#SBATCH --job-name=apj_figs
#SBATCH --account=TG-PHY260428
#SBATCH --partition=icx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=apj_figs.%j.log
#SBATCH --error=apj_figs.%j.log
# The 200G heap hint is for full 1024^3 reduction on one ICX node.
# Enable nounset only after sourcing the environment script.
set +u
set -Ee -o pipefail
APJ_PHASE=bootstrap
apj_exit() {
    local rc=$?
    trap - EXIT
    if [[ $rc -eq 0 && $APJ_PHASE != complete ]]; then
        printf 'ERROR: script exited before completing the build (phase: %s).\n' "$APJ_PHASE" >&2
        rc=1
    fi
    printf '\n[%s] job=%s phase=%s exit=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SLURM_JOB_ID:-unset}" "$APJ_PHASE" "$rc"
    if [[ $rc -ne 0 ]]; then
        printf 'FAILED: see the first error above. Completed caches are retained.\n' >&2
    fi
    exit "$rc"
}
trap apj_exit EXIT
trap 'printf "ERROR: phase=%s source=%s line=%s exit=%s\n" "$APJ_PHASE" "${BASH_SOURCE[0]}" "$LINENO" "$?" >&2' ERR

printf '[%s] starting ApJ job=%s node=%s submission=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SLURM_JOB_ID:-unset}" "$(hostname)" "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -n ${SLURM_JOB_ID:-} ]] || {
    echo 'Submit with sbatch scripts/apj_figures.sbatch; do not run the reduction on a login node.' >&2
    exit 1
}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
readonly APJ_REPO="$(pwd -P)"
[[ -f "$APJ_REPO/production/make_all.jl" && -f "$APJ_REPO/Manifest.toml" ]] || {
    echo "Not the analysis repo: $APJ_REPO. Submit from Reconnection-Analysis/." >&2
    exit 1
}
printf '[%s] repo=%s account=%s partition=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$APJ_REPO" "${SLURM_JOB_ACCOUNT:-unknown}" "${SLURM_JOB_PARTITION:-unknown}"

APJ_PHASE=environment
APJ_ENV_FILE="${APJ_JULIA_ENV:-${HOME}/setup/julia_env.sh}"
if [[ -f "$APJ_ENV_FILE" ]]; then
    echo "Sourcing Julia environment: $APJ_ENV_FILE"
    # shellcheck disable=SC1090
    source "$APJ_ENV_FILE"
else
    # An explicit override is a requirement, whereas the default setup is optional.
    [[ -z ${APJ_JULIA_ENV:-} ]] || { echo "Missing APJ_JULIA_ENV: $APJ_ENV_FILE" >&2; exit 1; }
    echo "No $APJ_ENV_FILE; using the existing Julia installation or WORK/julia-1.12."
    if type module >/dev/null 2>&1; then
        module reset
    fi
    if [[ -z ${JULIA_DEPOT_PATH:-} && -n ${WORK:-} ]]; then
        export JULIA_DEPOT_PATH="${WORK}/julia_depot:"
    fi
fi
# Restore our directory/options even if the environment script changed them.
set -Eeuo pipefail
cd "$APJ_REPO"
# Use Julia's bundled libraries after module initialization.
unset LD_LIBRARY_PATH LD_PRELOAD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_LOAD_PATH='@:@stdlib'

APJ_PHASE=julia-discovery
if [[ -n ${JULIA_BIN:-} ]]; then
    APJ_JULIA="$(command -v "$JULIA_BIN")" || { echo "JULIA_BIN not executable: $JULIA_BIN" >&2; exit 127; }
elif command -v julia >/dev/null 2>&1; then
    APJ_JULIA="$(command -v julia)"
elif [[ -n ${WORK:-} && -x "${WORK}/julia-1.12/bin/julia" ]]; then
    APJ_JULIA="${WORK}/julia-1.12/bin/julia"
else
    echo 'Julia not found. Configure HOME/setup/julia_env.sh or set JULIA_BIN to the Julia executable before sbatch.' >&2
    exit 127
fi
printf 'Julia executable: %s\nDepot: %s\n' "$APJ_JULIA" "${JULIA_DEPOT_PATH:-Julia default}"
"$APJ_JULIA" --startup-file=no --version

APJ_PHASE=cpu-check
# Ignore OpenMP limits while retaining process affinity in the CPU count.
APJ_THREADS="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"
[[ "$APJ_THREADS" =~ ^[0-9]+$ && "$APJ_THREADS" -ge 40 ]] || {
    echo "Only $APJ_THREADS CPU(s) available; expected a whole ICX node. Check job affinity/resource allocation." >&2
    exit 1
}
printf 'Julia threads: %s; BLAS/OpenMP helper threads: 1\n' "$APJ_THREADS"
printf 'Data root override: %s; SCRATCH: %s\n' "${RECON_DATA_ROOT:-unset}" "${SCRATCH:-unset}"
printf 'Figures: %s\nCache: %s\nPreviews: %s\n' \
    "${APJ_FIG_DIR:-$APJ_REPO/../Paper/figures}" \
    "${APJ_CACHE_DIR:-$APJ_REPO/production/cache}" \
    "${APJ_PREVIEW_DIR:-$APJ_REPO/production/preview}"

APJ_PHASE=build
# Trailing arguments can select preflight or cached plotting instead of all stages.
echo 'Starting Julia pipeline (package loading may take time on the first run).'
"$APJ_JULIA" --startup-file=no --project="$APJ_REPO" -t "$APJ_THREADS" \
    --gcthreads=16,1 --heap-size-hint=200G \
    "$APJ_REPO/production/make_all.jl" --stage all --production "$@"
APJ_PHASE=complete
