# Use Makie's pinned FFmpeg executable with its JLL library paths.
using CairoMakie
process = run(ignorestatus(`$(CairoMakie.Makie.FFMPEG_jll.ffmpeg()) $ARGS`))
exit(process.exitcode)
