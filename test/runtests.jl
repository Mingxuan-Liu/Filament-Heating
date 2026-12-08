# Separate processes avoid collisions between standalone scripts' module globals.
repo = normpath(joinpath(@__DIR__, ".."))
tests = (
    "test_heating_statistics.jl",
    "test_production_diagnostics.jl",
    "test_snapshot_maps.jl",
    "test_spectrum_density.jl",
    "test_large_magnetic_spectrum.jl",
    "test_convergence_window_fraction.jl",
    "test_convergence_fraction_statistics.jl",
    "test_emission_map_data.jl",
    "test_temperature_energetics.jl",
    "test_temperature_energetics_parallel.jl",
    "test_temperature_energetics_latest.jl",
    "test_volume_export.jl",
    "test_volume_sequence.jl",
)
for file in tests
    println("\nRunning ", file)
    run(Cmd(`$(Base.julia_cmd()) --startup-file=no --project=$repo -t 4 $(joinpath(@__DIR__, file))`; dir=repo))
end
