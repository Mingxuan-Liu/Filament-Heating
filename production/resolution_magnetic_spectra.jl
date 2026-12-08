# Compare native magnetic spectra along the paper's sampled 5η_ref sequence.
include(joinpath(@__DIR__, "highres_magnetic_spectra.jl"))

const RESOLUTION_SPECTRUM_RUNS = ("128_eta1.3e-2", "256_eta5e-3", SPECTRUM_512_RUN, HIGHRES_RUNS...)

"""Read a transferred native spectrum from its recorded provenance and shell energies."""
function cached_resolution_series(cache_dir, run, estimator)
    path = joinpath(cache_dir, "$run.h5")
    target = single_spectrum_target(run)
    tag = lpad(string(target.index), 5, '0')
    h5open(path, "r") do f
        read_attribute(f, "source_basename") == "$run.out2.$tag.athdf" ||
            error("Unexpected source snapshot in $path")
        read_attribute(f, "estimator_sha256") == estimator ||
            error("Estimator digest differs in $path")
        read_attribute(f, "nx2") == target.nx && read_attribute(f, "nx3") == target.nx &&
            read_attribute(f, "nu_iso") == target.eta || error("Grid or viscosity differs in $path")
        kn, edges, energy = [read(f, "spectra/" * key) for key in
                             ("kn", "k_edges", "magnetic_shell_energy")]
        read_attribute(f, "arrays_sha256") == magnetic_arrays_hash(kn, edges, energy) ||
            error("Spectrum checksum differs in $path")
        total, dc = read_attribute(f, "real_energy"), read_attribute(f, "dc_energy")
        isfinite(total) && 0 <= dc <= total * (1 + 5e-9) &&
            isapprox(sum(energy) + dc, total; rtol=5e-9) || error("Magnetic Parseval check failed in $path")
    end
    # This reader also checks run, time, resistivity, native grid and angular bin edges.
    return highres_spectrum_series(run, target.index; native_cache=path)
end
