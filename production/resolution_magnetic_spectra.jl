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

"""Render all five resolutions from portable caches, keeping each curve on its own native grid."""
function render_five_resolution_spectra(cache_dir; fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR)
    estimator = magnetic_estimator_hash()
    series = [cached_resolution_series(cache_dir, run, estimator) for run in RESOLUTION_SPECTRUM_RUNS]
    colors = [resolution_style(s.nx1).color for s in series]
    return render_highres_spectra(series, "magnetic_spectra_128_256_512_1024_2048"; fig_dir,
                                  preview_dir, colors, legend_style=RESOLUTION_SPECTRA_LEGEND_STYLE,
                                  label_snapshot=false)
end

function render_resolution_campaign(campaign; fresh_all::Bool)
    runs = fresh_all ? (HIGHRES_RUNS..., SPECTRUM_512_RUN) : HIGHRES_RUNS
    paths = map(run -> joinpath(campaign, "$run.h5"), runs)
    estimator = magnetic_estimator_hash()
    jobs = map(runs, paths) do run, path
        target = single_spectrum_target(run)
        validate_magnetic_cache(path, run, target, highres_native_path(run, target.index), estimator)
        h5open(path, "r") do f
            haskey(attrs(f), "slurm_job_id") ? read_attribute(f, "slurm_job_id") : nothing
        end
    end
    all(==(first(jobs)), jobs) || error("Spectra in $campaign came from different jobs")
    if fresh_all && haskey(ENV, "SLURM_JOB_ID")
        first(jobs) == ENV["SLURM_JOB_ID"] || error("Expected fresh spectra from the current job in $campaign")
    end
    cache1024, cache2048 = paths[1:2]
    native512 = fresh_all ? paths[3] : nothing
    if fresh_all
        for (run, path) in zip(HIGHRES_RUNS, paths)
            make_single_magnetic_spectrum(run, single_spectrum_target(run).index; native_cache=path)
        end
        make_highres_magnetic_comparison(cache1024, cache2048)
    end
    return make_resolution_magnetic_comparison(cache1024, cache2048; native512)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 2 && ARGS[1] == "--render-five"
        println("Resolution comparison: ", render_five_resolution_spectra(ARGS[2]))
    elseif length(ARGS) == 2 && ARGS[1] in ("--render-all", "--render-comparison")
        println("Resolution comparison: ", render_resolution_campaign(ARGS[2]; fresh_all=ARGS[1] == "--render-all"))
    else
        error("Use --render-five CACHE_DIRECTORY, --render-all FRESH_CAMPAIGN or --render-comparison EXISTING_PAIR_CAMPAIGN")
    end
end
