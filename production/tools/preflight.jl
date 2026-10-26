# Check input availability, grid metadata, and reduction memory before field reads.
# The standalone command exits nonzero when requirements are not met.

# History-only caches and snapshot caches satisfy different requirements.
include(joinpath(@__DIR__, "..", "cache_io.jl"))
using Printf

const _GB = 1024.0^3        # leading underscore: this file is included into Main

# Memory estimates include resident Float32 fields, the dataset read buffer,
# and concurrent profile work arrays. These are estimates, not measured peaks.
_resident(ncells, nvars) = nvars * ncells * 4.0
_read_peak(ncells, nvars) = 2 * _resident(ncells, nvars)
_work_peak(ncells, nvars, nt) = _resident(ncells, nvars) + nt * 7 * 8.0 * ncells
_slice_peak(nx, nvars) = _resident(nx[1] * nx[2], nvars) +
                         32 * 8.0 * nx[1] * nx[2] + 0.5 * _GB

"""Check required inputs and memory estimates before reduction; return true on success."""
function preflight(cfg)
    problems = String[]
    notes    = String[]
    fail(msg) = push!(problems, msg)

    println("─"^78)
    @printf("machine      %s\ndata_root    %s\nthreads      %d\ntotal memory %.0f GB\n",
            MACHINE, data_root(), Threads.nthreads(), Sys.total_memory() / _GB)
    println("figures  → $FIG_DIR\ncache    → $CACHE_DIR")
    println("─"^78)

    function check_snapshot_run(run_name; slices_only::Bool = false)
        dir = try resolve_job_dir(run_name) catch err; fail("cannot resolve \"$(run_name)\": $err"); "" end
        if !isempty(dir)
            @printf("  %-22s %s\n", run_name, dir)
            if !isdir(dir)
                fail("$(run_name): directory does not exist under $(data_root())")
            else
                files   = readdir(dir)
                athdfs  = sort!(filter(f -> endswith(f, ".athdf"), files))
                athin   = filter(f -> startswith(f, "athinput."), files)
                isempty(athin)  && fail("$(run_name): no athinput.* — run_params cannot read η, T₀ or the mesh")
                isempty(athdfs) && fail("$(run_name): no .athdf snapshots — nothing to reduce")
                cool = try basename(find_cool_table(dir)) catch; fail("$(run_name): no *_cooling.txt in the run directory"); "—" end
                @printf("  %-22s %d .athdf, %d athinput, cooling table %s\n",
                        "holdings", length(athdfs), length(athin), cool)

                snaps = try production_snapshots(run_name) catch err
                    fail("$(run_name): cannot select snapshots — $err"); []
                end
                slices_only && !isempty(snaps) && (snaps = [last(snaps)])
                # Select by saved HDF5 Time; report unreadable metadata as a blocker.
                g = isempty(snaps) ? nothing : try
                    athdf_grid(joinpath(dir, last(snaps).file))
                catch err
                    fail("$(run_name): cannot read the grid from $(last(snaps).file) — $err")
                    nothing
                end
                if g !== nothing
                    nvars = 16      # prim (8) + uov (8); the reader assembles every variable present
                    ncells = prod(g.nx)
                    @printf("  %-22s %s (level %d, root %s)\n", "data grid",
                            join(g.nx, "×"), g.level, join(g.root_grid_size, "×"))
                    g.level == 0 || push!(notes,
                        "the snapshots are uniformly REFINED: the data grid is $(join(g.nx, "×")), " *
                        "not the athinput's root $(join(g.root_grid_size, "×")) — every label and " *
                        "every memory number below follows the data, as reduce.jl does")

                    if slices_only
                        # Slice memory includes fields, Float64 workspaces, and runtime/metadata headroom.
                        need = _slice_peak(g.nx, nvars)
                        @printf("  %-22s latest midplane only, estimated peak %.2f GB\n",
                                "memory (est.)", need / _GB)
                    else
                        res, rd = _resident(ncells, nvars), _read_peak(ncells, nvars)
                        nunits = isdefined(Main, :PROFILE_QUANTITIES) ?
                                 2 * length(getfield(Main, :PROFILE_QUANTITIES)) : 22
                        nt = safe_ntasks(6 * 8 * ncells; reserved = res,
                                         cap = min(nunits, Threads.nthreads()), what = "profile task")
                        wk = _work_peak(ncells, nvars, nt)
                        @printf("  %-22s resident %.0f GB | read peak %.0f GB | profiles peak %.0f GB at %d task(s)\n",
                                "memory (est.)", res / _GB, rd / _GB, wk / _GB, nt)
                        need = max(rd, wk)
                    end
                    if need > 0.92 * Sys.total_memory()
                        fail(@sprintf("%s needs ≈%.2f GB; this machine has %.0f GB. Use sufficient memory or restrict the build to --figs snapshot_maps for a midplane-only reduction.",
                                      run_name, need / _GB, Sys.total_memory() / _GB))
                    end

                    isempty(snaps) || @printf("  %-22s %s t_eddy (indices %s)\n", "will reduce",
                            join([@sprintf("%.2f", s.t_eddy) for s in snaps], ", "),
                            join([string(s.index) for s in snaps], ", "))
                end
            end
        end
    end

    maps_only = snapshot_maps_only(cfg)
    if !maps_only
        println("MAIN RUN (profiles, heating/cooling, phase diagrams, cooling equilibria)")
        check_snapshot_run(cfg.run)
    end
    if includes_snapshot_maps(cfg) && (maps_only || snapshot_maps_run(cfg) != cfg.run)
        println("\nSNAPSHOT MAPS (latest midplane; no full-volume allocation)")
        check_snapshot_run(snapshot_maps_run(cfg); slices_only = true)
    end
    maps_only && return _preflight_verdict(problems, notes)

    function survey_report(title, names, need_athdf::Bool)
        println("\n$title")
        # Spectra require a snapshot cache; histories require only run-level products.
        cached(n) = !cfg.force && (need_athdf ? has_snapshot_cache(n) : isfile(run_cache_path(n)))
        for n in names
            d = try resolve_job_dir(n) catch; "" end
            if isempty(d) || !isdir(d)
                # An existing reduced cache can be used without the raw run directory.
                if cached(n)
                    push!(notes, "$n: no directory under $(data_root()), but its cache is present")
                    @printf("  %-22s cached (no directory)\n", n)
                else
                    fail("$n: directory not found under $(data_root()), and no reusable cache is permitted (check --force)")
                    @printf("  %-22s MISSING\n", n)
                end
                continue
            end
            files  = readdir(d)
            nathdf = count(endswith(".athdf"), files)
            nhst   = count(endswith(".hst"), files)
            ok = need_athdf ? (nathdf > 0 && nhst >= 0) : nhst > 0
            @printf("  %-22s %3d .athdf, %d .hst%s\n", n, nathdf, nhst, ok ? "" : "   ← unusable")
            if need_athdf && nathdf == 0
                cached(n) ?
                    push!(notes, "$n: no .athdf here, but a reduced SNAPSHOT is cached — the spectra figure will use that") :
                    fail("$n: no .athdf, and no reusable snapshot cache — the magnetic-spectra figure needs raw data with --force")
            end
            !need_athdf && nhst == 0 &&
                fail("$n: no .hst — the survey-history figure needs it")
        end
    end
    survey_report("SPECTRA_RUNS (magnetic spectra — needs snapshots)", SPECTRA_RUNS, true)
    survey_report("HISTORY_RUNS (survey history — needs .hst only)", HISTORY_RUNS, false)

    # Compare the survey and fiducial decks for shared physics.
    # Diffusivities and resolution are intentionally allowed to differ.
    function deck_of(n)
        p, h = run_params(n), heat_params(n)
        return (kappa = p.kappa_iso, beta = p.beta, tcut = h.tcut_frac, twidth = h.tcut_width,
                dedt = h.dedt, heat = h.dedt_heat_cgs,
                table = basename(find_cool_table(resolve_job_dir(n))))
    end
    println("\nDECKS — the survey against PRODUCTION_RUN (only η = ν may differ)")
    ref = try deck_of(cfg.run) catch err; push!(notes, "cannot read $(cfg.run)'s deck: $err"); nothing end
    if ref !== nothing
        @printf("  %-22s κ = %.1e  β = %.0f  taper %.2f/%.3f  dedt %.0f  Γ %.4e  %s\n",
                cfg.run, ref.kappa, ref.beta, ref.tcut, ref.twidth, ref.dedt, ref.heat, ref.table)
        for n in unique(vcat(SPECTRA_RUNS, HISTORY_RUNS))
            d = try deck_of(n) catch; continue end
            diff = [k for k in keys(ref) if d[k] != ref[k]]
            @printf("  %-22s κ = %.1e  β = %.0f  taper %.2f/%.3f  dedt %.0f  Γ %.4e  %s%s\n",
                    n, d.kappa, d.beta, d.tcut, d.twidth, d.dedt, d.heat, d.table,
                    isempty(diff) ? "" : "   ← differs: " * join(diff, ", "))
            isempty(diff) || push!(notes,
                "$n's deck differs from $(cfg.run) in " * join(diff, ", ") *
                " — the figures built from the two are then NOT one experiment; say so in the captions")
        end
    end

    unl = unlisted_history_runs()
    isempty(unl) || push!(notes, "survey-shaped directories NOT in HISTORY_RUNS: " * join(unl, ", "))

    return _preflight_verdict(problems, notes)
end

function _preflight_verdict(problems, notes)
    println("\n" * "─"^78)
    for n in notes; println("NOTE     ", n); end
    if isempty(problems)
        println("PREFLIGHT OK — every input the build needs is present and one snapshot fits.")
        return true
    end
    for p in problems; println("BLOCKER  ", p); end
    println("\nPREFLIGHT FAILED ($(length(problems)) blocker(s)) — fix these before spending node time.")
    return false
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli()
    banner(cfg)
    exit(preflight(cfg) ? 0 : 1)
end
