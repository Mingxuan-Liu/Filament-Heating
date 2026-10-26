#!/bin/bash
# Retain the launcher's PMI/Slurm rank variables, but isolate Julia's libraries.
# Never call `module reset` inside an ibrun worker.
set -eu
volume_julia_root=${JULIA_ROOT:-${WORK:?WORK is not defined}/apps/julia}
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-${WORK:?WORK is not defined}/julia_depot:}
export JULIA_CPU_TARGET=${JULIA_CPU_TARGET:-skylake-avx512}
export JULIA_PKG_PRECOMPILE_AUTO=0
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
# Limit helper libraries without changing Julia's configured thread count.
export OMP_NUM_THREADS=1
exec env -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH LD_LIBRARY_PATH= \
    "$volume_julia_root/bin/julia" "$@"
