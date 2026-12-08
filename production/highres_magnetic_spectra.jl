# Reduce the two pinned native snapshots into a new campaign, then render the
# two individual spectra and their comparison from that campaign’s shell energies.
using HDF5, SHA
include(joinpath(@__DIR__, "single_magnetic_spectrum.jl"))
include(joinpath(@__DIR__, "large_magnetic_spectrum.jl"))

spectrum_file_hash(path) = bytes2hex(open(sha256, path))
function magnetic_estimator_hash()
    files = [@__FILE__, joinpath(@__DIR__, "large_magnetic_spectrum.jl"),
             joinpath(REPO_ROOT, "file_reader.jl"), joinpath(REPO_ROOT, "field_deriver.jl")]
    return bytes2hex(sha256(join(spectrum_file_hash.(files), "\n")))
end
magnetic_arrays_hash(kn, edges, energy) = bytes2hex(sha256(reinterpret(UInt8, vcat(kn, edges, energy))))

function validate_magnetic_cache(path, run, target, source, estimator)
    h5open(path, "r") do f
        a = HDF5.attributes(f)
        required = (schema_version=1, run=run, index=target.index, t_code=target.t_code,
                    nx1=target.nx, nx2=target.nx, nx3=target.nx, eta_ohm=target.eta,
                    source_basename=basename(source), estimator_sha256=estimator)
        for (k, v) in pairs(required)
            key = String(k)
            haskey(a, key) && read(a[key]) == v || error("Invalid $key in $path")
        end
        if isfile(source)
            st = stat(source)
            read(a["source_bytes"]) == st.size && read(a["source_mtime_unix"]) == st.mtime ||
                error("Snapshot size or modification time differs from $path")
            read(a["deck_sha256"]) == spectrum_file_hash(athinput_path(run)) ||
                error("Run deck differs from $path")
        end
        kn, edges, energy = [read(f, "spectra/" * key) for key in
                             ("kn", "k_edges", "magnetic_shell_energy")]
        read(a["arrays_sha256"]) == magnetic_arrays_hash(kn, edges, energy) ||
            error("Spectrum checksum differs in $path")
        real_energy, dc_energy = read(a["real_energy"]), read(a["dc_energy"])
        all(x -> isfinite(x) && x >= 0, energy) &&
            isfinite(real_energy) && 0 <= dc_energy <= real_energy * (1+5e-9) &&
            abs(sum(energy) + dc_energy - real_energy) <= 5e-9 * max(real_energy, floatmin()) ||
            error("Magnetic Parseval check failed in $path")
    end
end

function write_magnetic_cache(path, run, target, source, estimator)
    deck = athinput_path(run)
    p = run_params(run)
    p.raw["job"]["problem_id"] == run && p.eta_ohm == target.eta && p.nu_iso == target.eta ||
        error("Selected deck does not match $run, eta=nu=$(target.eta): $deck")
    stamp = stat(source)
    deck_digest = spectrum_file_hash(deck)
    s = native_magnetic_spectrum(source, p; expected_grid=target.nx,
                                 expected_time=target.t_code, workers=Threads.nthreads())
    after = stat(source)
    (stamp.size, stamp.mtime) == (after.size, after.mtime) &&
        spectrum_file_hash(deck) == deck_digest || error("An input changed during the reduction")
    grid = athdf_grid(source)
    mkpath(dirname(path))
    mktemp(dirname(path)) do tmp, io
        close(io)
        h5open(tmp, "w") do f
            a = HDF5.attributes(f)
            for (k,v) in pairs((schema_version=1, run=run, index=target.index,
                    t_code=target.t_code, t_eddy=target.t_code/eddy_turnover_time(p),
                    nx1=grid.nx[1], nx2=grid.nx[2], nx3=grid.nx[3], level=grid.level,
                    root_grid=collect(grid.root_grid_size), Lx1=p.Lx1, eta_ohm=p.eta_ohm,
                    nu_iso=p.nu_iso, source_basename=basename(source), source_bytes=stamp.size,
                    source_mtime_unix=stamp.mtime, deck_sha256=deck_digest,
                    estimator_sha256=estimator, arrays_sha256=magnetic_arrays_hash(s.kn,s.k_edges,s.magnetic_shell_energy),
                    dc_energy=s.dc_energy, real_energy=s.real_energy, parseval_error=s.parseval_error,
                    fft_workers=s.fft_workers, memory_estimate_bytes=s.memory_estimate_bytes))
                a[String(k)] = v
            end
            if haskey(ENV, "SLURM_JOB_ID")
                a["slurm_job_id"] = ENV["SLURM_JOB_ID"]
            end
            g = create_group(f, "spectra")
            for k in (:kn, :k_edges, :magnetic_shell_energy)
                g[String(k)] = getproperty(s,k)
            end
        end
        validate_magnetic_cache(tmp, run, target, source, estimator)
        Base.Filesystem.rename(tmp, path)
    end
    @info "Saved magnetic shell energies" path nonzero_mode_energy=sum(s.magnetic_shell_energy) mean_field_energy=s.dc_energy parseval_error=s.parseval_error
end

const HIGHRES_RUNS = ("1024_eta8e-4", "2048_eta3e-4")

function highres_native_path(run, index)
    tag = lpad(string(index), 5, '0')
    return joinpath(resolve_job_dir(run), "$run.out2.$tag.athdf")
end

function fresh_highres_spectrum(run, campaign)
    target = single_spectrum_target(run)
    source = highres_native_path(run, target.index)
    isfile(source) || error("Fresh reduction requires the native magnetic fields in $source")
    path = joinpath(campaign, "$run.h5")
    ispath(path) && error("Fresh spectrum already exists in $campaign: $path")
    write_magnetic_cache(path, run, target, source, magnetic_estimator_hash())
    return path
end

function render_highres_pair(campaign)
    estimator = magnetic_estimator_hash()
    paths = map(HIGHRES_RUNS) do run
        target = single_spectrum_target(run)
        path = joinpath(campaign, "$run.h5")
        validate_magnetic_cache(path, run, target, highres_native_path(run,target.index), estimator)
        if haskey(ENV, "SLURM_JOB_ID")
            h5open(path, "r") do f
                read_attribute(f, "slurm_job_id") == ENV["SLURM_JOB_ID"] ||
                    error("Fresh spectrum belongs to a different Slurm job: $path")
            end
        end
        return path
    end
    for (run, path) in zip(HIGHRES_RUNS, paths)
        make_single_magnetic_spectrum(run, single_spectrum_target(run).index; native_cache=path)
    end
    return make_highres_magnetic_comparison(paths...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) == 3 && ARGS[1] == "--fresh"
        println("Fresh shell energies: ", fresh_highres_spectrum(ARGS[2], ARGS[3]))
    elseif length(ARGS) == 2 && ARGS[1] == "--render-pair"
        println("Comparison: ", render_highres_pair(ARGS[2]))
    else
        error("Use --fresh RUN CAMPAIGN_DIR or --render-pair CAMPAIGN_DIR")
    end
end
