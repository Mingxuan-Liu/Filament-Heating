#!/bin/bash
# Expose the repository's pinned FFmpeg + libx264 without another installation.
set -eu
volume_script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$volume_script_dir/volume_julia.sh" --startup-file=no --threads=1 --gcthreads=1 \
    --project="$volume_script_dir/.." "$volume_script_dir/volume_ffmpeg.jl" "$@"
