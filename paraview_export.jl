# !/usr/bin/env julia
# Bounded-memory Athena++ → parallel VTK + browser-volume export.
include(joinpath(@__DIR__, "visualization", "export_volume.jl"))
if abspath(PROGRAM_FILE) == @__FILE__
    volume_main()
end
