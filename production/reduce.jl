# Reduce one snapshot at a time into HDF5 products.
# Slices-only mode reads a midplane; profiles and spectra require full-volume fields.
# Saved in-situ heating is converted with pres_cgs/time_cgs.

include(joinpath(@__DIR__, "runs.jl"))

using HDF5
using SHA: sha256
include(joinpath(@__DIR__, "heating_statistics.jl"))
using FFTW
using OhMyThreads: tmap
using Printf
using Dates: now, UTC

function _reduction_stage(f, label)
    @info "[$(now(UTC))Z] starting $label"
    flush(stderr)
    t0 = time()
    result = f()
    @info "[$(now(UTC))Z] finished $label ($(round(time() - t0; digits = 1)) s)"
    flush(stderr)
    return result
end

# Use the same temperature bins as the diagnostic conditional profiles.
const PROF_T_MIN_FRAC = 1.0e-3      # × T0
const PROF_T_MAX_FRAC = 1.0e2       # × T0
const PROF_NBINS      = 128
const PROF_NSIGMA     = 2

# Both phase channels use one logarithmic histogram grid.
const PHASE_T_RANGE     = (1.0e-3, 1.0e2)    # T/T0
const PHASE_RATIO_RANGE = (1.0e-5, 1.0e3)    # Q/(n_e n_H Λ)
const PHASE_NX, PHASE_NY = 128, 128

_f32(a) = Array{Float32}(a)
_f64(a) = Array{Float64}(a)

"""Write `v` at `path` in an open HDF5 file, replacing anything already there."""
function _put!(fid, path::AbstractString, v)
    haskey(fid, path) && delete_object(fid, path)
    write(fid, path, v)
end

"""Λ(T_cgs) over an arbitrary array, with the table columns hoisted once (type-stable)."""
function _lambda_of(cool_table::Dict, T_cgs::AbstractArray)
    T_tab   = cool_table["T"]::Vector{Float64}
    Lam_tab = cool_table["Lambda"]::Vector{Float64}
    out = Array{Float64}(undef, size(T_cgs))
    @inbounds for i in eachindex(T_cgs)
        out[i] = interp_cool_table(T_tab, Lam_tab, Float64(T_cgs[i]))
    end
    return out
end

"""Build six midplane fields, evaluating cooling only on that plane.
Use saved in-situ heating and convert rates with pres_cgs/time_cgs."""
function midplane_slices(params, data::Dict, cool_table::Dict)
    units = params.units
    # Midplane and full-volume readers select the same physical layer.
    k_mid = get(data, "k_mid", length(data["x3"]) ÷ 2)

    x  = Float64.(data["x1"]) ./ params.Lx1
    y  = Float64.(data["x2"]) ./ params.Lx2

    rho_s   = Float64.(@view data["rho"][:, :, k_mid])
    press_s = Float64.(@view data["press"][:, :, k_mid])
    T_s     = temperature(rho_s, press_s)
    beta_s  = plasma_beta(press_s,
                          Float64.(@view data["Bcc1"][:, :, k_mid]),
                          Float64.(@view data["Bcc2"][:, :, k_mid]),
                          Float64.(@view data["Bcc3"][:, :, k_mid]))

    q_cgs   = units.pres_cgs / units.time_cgs
    ohm_s   = Float64.(@view data["ohmic_heating"][:, :, k_mid])   .* q_cgs
    visc_s  = Float64.(@view data["viscous_heating"][:, :, k_mid]) .* q_cgs

    n_cgs   = rho_s .* units.n_cgs
    Lam_s   = _lambda_of(cool_table, T_s .* units.temp_cgs)
    cool_s  = cooling_rate_cgs.(n_cgs, Lam_s)

    return (k_mid = get(data, "k_mid_global", k_mid), x = _f32(x), y = _f32(y),
            rho = _f32(rho_s ./ params.rho0),
            T   = _f32(T_s ./ params.T0),
            beta = _f32(beta_s),
            ohm = _f32(ohm_s), visc = _f32(visc_s),
            ratio_tot = _f32((ohm_s .+ visc_s) ./ cool_s))
end

"""Quantities cached for each temperature-bin weighting."""
const PROFILE_QUANTITIES =
    [:pdf, :rho, :Ms, :vA, :beta, :cool, :ohm, :visc, :frac_ohm, :frac_visc, :frac_tot]

"""Dispatch the shared profile kernel and normalize temperature, Alfvén speed, and rates."""
function one_profile(q::Symbol, params, data::Dict, cool_table::Dict,
                     T_min::Real, T_max::Real, method::Symbol)
    kw = (; method = method, num_bins = PROF_NBINS)
    kws = (; kw..., nsigma = PROF_NSIGMA)
    if q === :pdf
        T, v = temp_pdf(params, data, T_min, T_max; kw...)
        return (T = T ./ params.T0, v = v, lo = fill(NaN, length(v)), hi = fill(NaN, length(v)))
    end
    T, v, lo, hi =
        q === :rho       ? avg_rho(params, data, T_min, T_max; kws...)                          :
        q === :Ms        ? avg_Ms(params, data, T_min, T_max; kws...)                           :
        q === :vA        ? avg_valfven(params, data, T_min, T_max; kws...)                      :
        q === :beta      ? avg_beta(params, data, T_min, T_max; kws..., mode = :mean_of_ratios) :
        q === :cool      ? avg_Edot_cool(params, data, T_min, T_max, cool_table; kws...)        :
        q === :ohm       ? avg_ohm(params, data, T_min, T_max; kws...)                          :
        q === :visc      ? avg_visc_heat(params, data, T_min, T_max; kws...)                    :
        q === :frac_ohm  ? avg_heat_cool_frac(params, data, T_min, T_max, cool_table;
                                              kws..., channel = :ohmic)                         :
        q === :frac_visc ? avg_heat_cool_frac(params, data, T_min, T_max, cool_table;
                                              kws..., channel = :viscous)                       :
        q === :frac_tot  ? avg_heat_cool_frac(params, data, T_min, T_max, cool_table;
                                              kws..., channel = :total)                         :
        error("one_profile: unknown quantity :$q")

    # Normalize cached Alfvén speed by the initial sound speed.
    if q === :vA
        v, lo, hi = v ./ params.cs0, lo ./ params.cs0, hi ./ params.cs0
    end
    return (T = T ./ params.T0, v = v, lo = lo, hi = hi)
end

"""Histogram both heating/cooling channels on the same logarithmic grid."""
function phase_grids(params, data::Dict, cool_table::Dict)
    f = ohmic_cooling_fields(params, data, cool_table)
    T_over_T0 = Float64.(f.T_cgs) ./ params.temp0_cgs
    a = phase_histogram_2d(T_over_T0, f.ratio, PHASE_T_RANGE..., PHASE_RATIO_RANGE...;
                           nx = PHASE_NX, ny = PHASE_NY)
    b = phase_histogram_2d(T_over_T0, f.visc_ratio, PHASE_T_RANGE..., PHASE_RATIO_RANGE...;
                           nx = PHASE_NX, ny = PHASE_NY)
    for (channel, h) in (("ohmic", a), ("viscous", b))
        h.n_clipped == 0 && continue
        pct = round(100 * h.n_clipped / length(T_over_T0); digits = 2)
        @warn "phase_grids: $channel clipped $(h.n_clipped) cells ($pct% of all cells). " *
              "T/T0 outside $(PHASE_T_RANGE): below=$(h.n_x_low), above=$(h.n_x_high); " *
              "Q/cooling outside $(PHASE_RATIO_RANGE): below=$(h.n_y_low), above=$(h.n_y_high). " *
              "Per-bound counts can overlap; nonpositive values are excluded separately. " *
              "Inspect the crossed bounds before changing the phase window."
    end
    bounds(h) = (T_low = h.n_x_low, T_high = h.n_x_high,
                 ratio_low = h.n_y_low, ratio_high = h.n_y_high)
    return (T = a.x_centres, ratio = a.y_centres, H_ohm = a.H, H_visc = b.H,
            n_clipped_ohm = a.n_clipped, n_clipped_visc = b.n_clipped,
            clipped_bounds_ohm = bounds(a), clipped_bounds_visc = bounds(b))
end

"""Return k^(5/3) times Fourier-energy shell sums against kL/(2pi), with smoothed curves.
The logarithmic shell sums are not divided by shell width."""
function compensated_spectra(params, data::Dict)
    L = params.Lx1
    out = Dict{Symbol,Any}()
    for (sym, energy) in ((:E, :kinetic), (:M, :magnetic))
        k, Ek = turb_spectrum(params, data, energy)
        kn    = k .* L ./ (2π)
        cEk   = k .^ (5 / 3) .* Ek
        kn_s, cEk_s = smooth_spectrum(kn, cEk)
        out[sym] = (kn = kn, c = cEk, kn_s = kn_s, c_s = cEk_s)
    end
    return (kn = out[:E].kn, Ek = out[:E].c, kn_s = out[:E].kn_s, Ek_s = out[:E].c_s,
            Mk = out[:M].c,  Mk_s = out[:M].c_s)
end

"""Reduce requested slices, profiles, spectra, or phase histograms from one snapshot.
Release its fields before loading another."""
function reduce_snapshot(run_name::AbstractString, snap, params, cool_table::Dict;
                         kinds = (:slices, :profiles, :spectra, :phase),
                         force::Bool = false)
    out = snap_cache_path(run_name, snap.index)
    mkpath(dirname(out))
    if !force && isfile(out) && _cache_complete(out, kinds)
        @info "  cached  $(basename(out))  (t/t_eddy = $(round(snap.t_eddy; digits = 2)))"
        return out
    end

    job_dir = resolve_job_dir(run_name)
    t0 = time()

    # Read a hyperslab when only slices are requested; avoid allocating a full cube.
    slab_only = Set(kinds) == Set((:slices,))
    @info "  reading $(snap.file)  (t/t_eddy = $(round(snap.t_eddy; digits = 2)))" *
          (slab_only ? "  [mid-plane slab only]" : "")
    data = _reduction_stage("snapshot $(snap.index): read") do
        slab_only ? read_hdf5_midplane(joinpath(job_dir, snap.file)) :
                    read_hdf5(joinpath(job_dir, snap.file))
    end

    # Use effective dimensions from the data, including uniform refinement,
    # when estimating memory and task concurrency.
    nx1, nx2, nx3 = data["nx"]
    ncells   = nx1 * nx2 * nx3
    resident = sum(sizeof(v) for v in values(data) if v isa AbstractArray; init = 0)
    if (nx1, nx2, nx3) != (params.nx1, params.nx2, params.nx3)
        @info "    uniformly refined snapshot: root $(params.nx1)×$(params.nx2)×$(params.nx3) " *
              "→ data $(nx1)×$(nx2)×$(nx3) (level $(data["level"]))"
    end

    T_min = PROF_T_MIN_FRAC * params.T0
    T_max = PROF_T_MAX_FRAC * params.T0

    results = Dict{Symbol,Any}()

    if :slices in kinds
        results[:slices] = _reduction_stage("snapshot $(snap.index): slices") do
            midplane_slices(params, data, cool_table)
        end
    end

    if :profiles in kinds
        # Reserve resident fields before allocating memory-limited profile tasks.
        units = [(q, m) for m in (:volume, :mass) for q in PROFILE_QUANTITIES]
        nt = safe_ntasks(6 * 8 * ncells; reserved = resident,
                         cap = min(length(units), Threads.nthreads()), what = "profile task")
        @info "    profiles: $(length(units)) unit(s), $nt concurrent on $(Threads.nthreads()) thread(s)"
        prof = _reduction_stage("snapshot $(snap.index): profiles") do
            tmap(units; ntasks = nt) do (q, m)
                (q, m, one_profile(q, params, data, cool_table, T_min, T_max, m))
            end
        end
        results[:profiles] = prof
    end

    if :spectra in kinds
        # Keep FFTW plans single-threaded; multithreaded large-grid plans have crashed.
        results[:spectra] = _reduction_stage("snapshot $(snap.index): spectra (FFTW threads=1)") do
            FFTW.set_num_threads(1)
            warm_fft_plan(nx1, nx2, nx3)
            compensated_spectra(params, data)
        end
    end

    if :phase in kinds
        results[:phase] = _reduction_stage("snapshot $(snap.index): phase histograms") do
            phase_grids(params, data, cool_table)
        end
    end

    # Release fields with empty! to avoid rebinding a variable captured by threaded tasks.
    _reduction_stage("snapshot $(snap.index): release fields and write cache") do
        empty!(data)
        GC.gc()
        _write_snapshot(out, run_name, snap, params, results, kinds)
    end
    @info "  wrote   $(basename(out))  ($(round(filesize(out) / 1e6; digits = 2)) MB, " *
          "$(round(time() - t0; digits = 1)) s)"
    return out
end

"""Does an existing cache file already hold every group `kinds` asks for?"""
function _cache_complete(path::AbstractString, kinds)
    try
        h5open(path, "r") do fid
            get(attrs(fid), "schema_version", -1) == CACHE_SCHEMA_VERSION || return false
            for k in kinds
                haskey(fid, String(k)) || return false
            end
            return true
        end
    catch
        return false
    end
end

function _write_snapshot(path, run_name, snap, params, results, kinds)
    # Publish a targeted midplane refresh atomically and retain existing volume products.
    preserve = isfile(path) && try
        h5open(path, "r") do fid
            a = attrs(fid)
            get(a, "schema_version", -1) == CACHE_SCHEMA_VERSION &&
            get(a, "run", "") == run_name && get(a, "index", -1) == snap.index &&
            get(a, "t_code", NaN) == snap.t_code
        end
    catch
        false # An unreadable old cache must not prevent a fresh reduction.
    end
    tmp = path * ".tmp"
    try
        preserve && cp(path, tmp; force = true)
        _write_snapshot_file(tmp, run_name, snap, params, results; preserve = preserve)
        mv(tmp, path; force = true)
    finally
        isfile(tmp) && rm(tmp)
    end
end

function _write_snapshot_file(path, run_name, snap, params, results; preserve::Bool)
    h5open(path, preserve ? "r+" : "w") do fid
        a = attrs(fid)
        a["schema_version"] = CACHE_SCHEMA_VERSION
        a["run"]     = String(run_name)
        a["index"]   = Int(snap.index)
        a["t_code"]  = Float64(snap.t_code)
        a["t_eddy"]  = Float64(snap.t_eddy)
        a["num_bins"]   = PROF_NBINS
        a["T_min_code"] = PROF_T_MIN_FRAC * params.T0
        a["T_max_code"] = PROF_T_MAX_FRAC * params.T0

        if haskey(results, :slices)
            s = results[:slices]
            a["k_mid"] = Int(s.k_mid)
            for f in (:x, :y, :rho, :T, :beta, :ohm, :visc, :ratio_tot)
                _put!(fid, "slices/$(f)", getfield(s, f))
            end
        end

        if haskey(results, :profiles)
            for (q, m, r) in results[:profiles]
                g = "profiles/$(m)"
                _put!(fid, "$g/T", _f64(r.T))
                _put!(fid, "$g/$(q)", _f64(r.v))
                if q !== :pdf
                    _put!(fid, "$g/$(q)_lo", _f64(r.lo))
                    _put!(fid, "$g/$(q)_hi", _f64(r.hi))
                end
            end
        end

        if haskey(results, :spectra)
            s = results[:spectra]
            for f in (:kn, :Ek, :Mk, :kn_s, :Ek_s, :Mk_s)
                _put!(fid, "spectra/$(f)", _f64(getfield(s, f)))
            end
        end

        if haskey(results, :phase)
            p = results[:phase]
            _put!(fid, "phase/T",      _f64(p.T))
            _put!(fid, "phase/ratio",  _f64(p.ratio))
            _put!(fid, "phase/H_ohm",  _f32(p.H_ohm))
            _put!(fid, "phase/H_visc", _f32(p.H_visc))
            a["phase_n_clipped_ohm"]  = Int(p.n_clipped_ohm)
            a["phase_n_clipped_visc"] = Int(p.n_clipped_visc)
            for channel in (:ohm, :visc)
                for (bound, count) in pairs(getproperty(p, Symbol("clipped_bounds_", channel)))
                    a["phase_n_clipped_$(channel)_$(bound)"] = Int(count)
                end
            end
        end
    end
    return path
end

"""Read effective dimensions and level from snapshot metadata. Without a usable
snapshot header, fall back to the input deck’s root-grid dimensions."""
function _data_grid(run_name::AbstractString, params, snaps)
    for s in snaps
        hasproperty(s, :file) || continue
        p = joinpath(resolve_job_dir(run_name), s.file)
        isfile(p) || continue
        try
            g = athdf_grid(p)
            return (g.nx, g.level)
        catch err
            @warn "could not read the grid from $(s.file); using the athinput root mesh" exception = err
            break
        end
    end
    return ((params.nx1, params.nx2, params.nx3), 0)
end

"""Cache the run’s cooling table, full history, input parameters, and snapshot index."""
function reduce_run_level(run_name::AbstractString, params, snaps; effective_grid = nothing)
    job_dir = resolve_job_dir(run_name)
    hp      = heat_params(run_name)
    cpath   = find_cool_table(job_dir)
    ct      = read_cool_table(cpath)
    t_et    = eddy_turnover_time(params)
    out     = run_cache_path(run_name)
    mkpath(dirname(out))

    hst = try
        read_hst(job_dir)
    catch err
        @warn "no readable .hst in $job_dir — history series will be absent" exception = err
        nothing
    end
    diss = hst_dissipation_ratios(hst)
    gnx, _ = isnothing(effective_grid) ? _data_grid(run_name, params, snaps) : effective_grid

    h5open(out, "w") do fid
        a = attrs(fid)
        a["schema_version"] = CACHE_SCHEMA_VERSION
        a["run"] = String(run_name)
        # Record effective HDF5 dimensions. Without a snapshot, history-only reduction
        # falls back to the input deck’s root-grid dimensions.
        for (k, v) in (("nx1", gnx[1]), ("nx2", gnx[2]), ("nx3", gnx[3]))
            a[k] = Int(v)
        end
        a["root_nx1"], a["root_nx2"], a["root_nx3"] = params.nx1, params.nx2, params.nx3
        for (k, v) in (("eta_ohm", params.eta_ohm), ("nu_iso", params.nu_iso),
                       ("kappa_iso", params.kappa_iso), ("gamma", params.gamma),
                       ("beta0", params.beta), ("rho0", params.rho0), ("T0", params.T0),
                       ("cs0", params.cs0), ("vA0", params.vA0), ("B0", params.B0),
                       ("Lx1", params.Lx1), ("V_domain", params.Lx1 * params.Lx2 * params.Lx3),
                       ("temp0_cgs", params.temp0_cgs),
                       ("n0_cgs", params.n0_cgs), ("pgas0", params.pgas0),
                       ("t_eddy_code", t_et), ("time_myr", params.units.time_myr),
                       ("dedt", hp.dedt), ("dedt_heat_cgs", hp.dedt_heat_cgs),
                       ("heat_tcut_frac", hp.tcut_frac), ("heat_tcut_width", hp.tcut_width),
                       ("halpha_T_lo_K", HALPHA_T_WINDOW_K[1]),
                       ("halpha_T_hi_K", HALPHA_T_WINDOW_K[2]))
            a[k] = Float64(v)
        end
        a["cool_table_path"] = String(cpath)

        _put!(fid, "cooling/T",      _f64(ct["T"]))
        _put!(fid, "cooling/Lambda", _f64(ct["Lambda"]))

        if hst !== nothing
            t = Float64.(hst[:, "time"])
            _put!(fid, "hst/time",   t)
            _put!(fid, "hst/t_eddy", t ./ t_et)
            for (name, col) in (("Edot_cool", "Edot cool"), ("Mean_Ms", "Mean Ms"),
                                ("T_min", "T min"), ("Mean_Ekin", "Mean Ekin"),
                                ("Mean_Emag", "Mean Emag"))
                _put!(fid, "hst/$name",
                      hasproperty(hst, Symbol(col)) ? Float64.(hst[:, col]) : fill(NaN, length(t)))
            end
        end
        if diss !== nothing
            for f in (:ohm_tot, :ohm_win, :visc_tot, :visc_win, :all_tot, :all_win)
                _put!(fid, "hst/$(f)", _f64(getfield(diss, f)))
            end
        end

        _put!(fid, "snaps/index",  Int[s.index for s in snaps])
        _put!(fid, "snaps/t_code", Float64[s.t_code for s in snaps])
        _put!(fid, "snaps/t_eddy", Float64[s.t_eddy for s in snaps])
    end
    @info "  wrote   $(basename(out))  ($(round(filesize(out) / 1e6; digits = 2)) MB)"
    return out
end

"""Reduce selected snapshots and run-level products into the run’s cache directory."""
function reduce_run(run_name::AbstractString;
                    kinds = (:slices, :profiles, :spectra, :phase),
                    n::Integer = N_SNAPSHOTS, force::Bool = false)
    params = run_params(run_name)
    snaps  = production_snapshots(run_name; n = n)
    ct     = cool_table_for(run_name)
    # Read effective dimensions from HDF5 metadata before loading fields.
    res = let (gnx, lvl) = _data_grid(run_name, params, snaps)
              lvl == 0 ? "$(gnx[1])³" : "$(gnx[1])³ (root $(params.nx1)³, level $lvl)"
          end
    @info "reduce $run_name — $res, η = $(params.eta_ohm), " *
          "$(length(snaps)) snapshot(s): " *
          join([@sprintf("%.2f", s.t_eddy) for s in snaps], ", ") * " t_eddy"

    rl = reduce_run_level(run_name, params, snaps)
    paths = String[]
    for s in snaps
        push!(paths, reduce_snapshot(run_name, s, params, ct; kinds = kinds, force = force))
        GC.gc()
    end
    return (rl, paths)
end

"""Reduce only the latest eligible snapshot for the requested product kinds."""
function reduce_last_snapshot(run_name::AbstractString;
                              kinds = (:spectra,), force::Bool = false)
    params = run_params(run_name)
    snaps  = probe_snapshots(resolve_job_dir(run_name), params)
    isempty(snaps) && error("reduce_last_snapshot($run_name): no snapshots.")
    ct = cool_table_for(run_name)
    reduce_run_level(run_name, params, [last(snaps)])
    return reduce_snapshot(run_name, last(snaps), params, ct; kinds = kinds, force = force)
end

"""Refresh run metadata and history without reading snapshot fields.
Preserve existing snapshot records; reuse a newer matching history cache unless forced."""
function reduce_history(run_name::AbstractString; force::Bool = false)
    out     = run_cache_path(run_name)
    job_dir = resolve_job_dir(run_name)
    hsts    = filter(endswith(".hst"), readdir(job_dir))
    isempty(hsts) && error("reduce_history($run_name): no .hst in $job_dir")
    hst_mtime = maximum(mtime(joinpath(job_dir, f)) for f in hsts)

    snaps = NamedTuple[]
    if isfile(out)
        fresh = false
        snaps = h5open(out, "r") do fid
            fresh = haskey(fid, "hst/time") && haskey(attrs(fid), "V_domain") &&
                    mtime(out) > hst_mtime
            haskey(fid, "snaps/index") || return NamedTuple[]
            idx, tc, te = read(fid, "snaps/index"), read(fid, "snaps/t_code"), read(fid, "snaps/t_eddy")
            NamedTuple[(index = idx[i], t_code = tc[i], t_eddy = te[i]) for i in eachindex(idx)]
        end
        if fresh && !force
            @info "  cached  $run_name/run.h5 (history is newer than the .hst)"
            return out
        end
    end
    params = run_params(run_name)
    return reduce_run_level(run_name, params, snaps;
                            effective_grid = history_effective_grid(run_name, params))
end

"""Resolve history-grid metadata from native headers or a validated prior run cache."""
function history_effective_grid(run_name, params)
    dir = resolve_job_dir(run_name)
    raw = any(endswith(".athdf"), readdir(dir)) ? probe_snapshots(dir, params) : NamedTuple[]
    if !isempty(raw)
        grid = athdf_grid(joinpath(resolve_job_dir(run_name), last(raw).file))
        return (grid.nx, grid.level)
    end
    path = run_cache_path(run_name)
    isfile(path) || return ((params.nx1, params.nx2, params.nx3), 0)
    h5open(path, "r") do f
        a = attrs(f)
        get(a, "schema_version", -1) == CACHE_SCHEMA_VERSION &&
            get(a, "run", "") == run_name || error("History cache identity differs: $path")
        root = (params.nx1, params.nx2, params.nx3)
        cached_root = ntuple(i -> Int(a["root_nx$i"]), 3)
        cached_root == root || error("History cache root grid differs from the input deck: $path")
        for (key, value) in (("eta_ohm", params.eta_ohm), ("nu_iso", params.nu_iso),
                             ("Lx1", params.Lx1))
            a[key] == value || error("History cache $key differs from the input deck: $path")
        end
        nx = ntuple(i -> Int(a["nx$i"]), 3)
        all(i -> nx[i] >= root[i] && nx[i] % root[i] == 0, 1:3) ||
            error("Invalid effective grid in history cache: $path")
        factors = nx .÷ root
        allequal(factors) && ispow2(first(factors)) ||
            error("History cache does not describe a uniform refinement: $path")
        return (nx, trailing_zeros(first(factors)))
    end
end

"""Read the latest eligible midplane using HDF5 effective-grid metadata.
Preserve other cached snapshots and products during the targeted refresh."""
function reduce_snapshot_maps(run_name::AbstractString; force::Bool = false)
    params = run_params(run_name)
    snap = last(production_snapshots(run_name))
    snaps = NamedTuple[]
    out = run_cache_path(run_name)
    if isfile(out)
        h5open(out, "r") do fid
            get(attrs(fid), "schema_version", -1) == CACHE_SCHEMA_VERSION || return
            haskey(fid, "snaps/index") || return
            idx, tc, te = read(fid, "snaps/index"), read(fid, "snaps/t_code"), read(fid, "snaps/t_eddy")
            for i in eachindex(idx)
                idx[i] == snap.index && continue
                tc[i] < snap.t_code && isfile(snap_cache_path(run_name, idx[i])) || continue
                push!(snaps, (index = idx[i], t_code = tc[i], t_eddy = te[i]))
            end
        end
    end
    push!(snaps, snap)
    sort!(snaps; by = s -> s.t_code)
    path = reduce_snapshot(run_name, snap, params, cool_table_for(run_name);
                           kinds = (:slices,), force = force)
    reduce_run_level(run_name, params, snaps)
    GC.gc()
    return path
end

"""Reduce the latest eligible snapshot into a small independent joint-heating cache."""
# Stream only density, pressure, and saved heating fields for the independent joint cache.
function reduce_heating_correlation(run_name::AbstractString; force::Bool=false)
    params = run_params(run_name)
    snap = last(production_snapshots(run_name))
    source = joinpath(resolve_job_dir(run_name), snap.file)
    out = joinpath(run_cache_dir(run_name), "heating_correlation.h5")
    input_hash = bytes2hex(sha256(read(athinput_path(run_name))))
    if !force && isfile(out)
        valid = h5open(out,"r") do f
            a = attrs(f)
            all(haskey(f,k) for k in ("edges","H_all","H_cold","cold_moments")) &&
            get(a,"heating_schema_version",-1) == HEATING_CACHE_VERSION &&
            get(a,"run","") == run_name && get(a,"source_snapshot","") == snap.file &&
            get(a,"source_size",-1) == filesize(source) &&
            get(a,"source_mtime",-1.) == mtime(source) &&
            get(a,"athinput_sha256","") == input_hash
        end
        valid && (@info "cached joint heating: $out"; return out)
    end
    s = HeatingAccumulator()
    grid = athdf_grid(source) # also rejects genuinely mixed-level AMR
    h5open(source,"r") do f
        variables = String.(read_attribute(f,"VariableNames"))
        datasets = String.(read_attribute(f,"DatasetNames"))
        counts = Int.(read_attribute(f,"NumVariables"))
        locations = Dict{String,Tuple{String,Int}}()
        offset=0
        for (dataset,n) in zip(datasets,counts)
            for j in 1:n; locations[variables[offset+j]] = (dataset,j); end
            offset += n
        end
        required = ("rho","press","ohmic_heating","viscous_heating")
        all(haskey(locations,k) for k in required) || error("Missing saved primitive/heating fields in $source")
        blocks = Int(read_attribute(f,"NumMeshBlocks"))
        mbcells = prod(Int.(read_attribute(f,"MeshBlockSize")))
        mbcells*blocks == prod(grid.nx) || error("Incomplete uniform-grid snapshot: $source")
        # Bound each four-field MeshBlock batch to about 64 MiB for Float32 input.
        batch = max(1, floor(Int, 64*2^20/(4*4*mbcells)))
        handles = [f[locations[k][1]] for k in required]
        try
            for firstblock in 1:batch:blocks
                rr = firstblock:min(firstblock+batch-1,blocks)
                fields = [handles[i][:,:,:,rr,locations[k][2]] for (i,k) in enumerate(required)]
                accumulate_heating!(s, fields..., params.units.pres_cgs/params.units.time_cgs,
                                    params.units.temp_cgs; T_window=HALPHA_T_WINDOW_K)
            end
        finally
            foreach(close,handles)
        end
    end
    fit = heating_fit(s)
    isfinite(fit.slope) || error("Too few or degenerate positive cold cells for a log-log heating fit: $source")
    # Check support for all requested population levels before caching.
    cold_contour_levels(s.cold; total=s.n_cold)
    mkpath(dirname(out))
    tmp = tempname(dirname(out))
    try
        h5open(tmp,"w") do f
            a=attrs(f)
            for (k,v) in (("heating_schema_version",HEATING_CACHE_VERSION),("run",String(run_name)),
                          ("source_snapshot",snap.file),("source_size",filesize(source)),
                          ("source_mtime",mtime(source)),("athinput_sha256",input_hash),
                          ("index",snap.index),("t_code",snap.t_code),("t_eddy",snap.t_eddy),
                          ("nx1",grid.nx[1]),("nx2",grid.nx[2]),("nx3",grid.nx[3]),
                          ("T_lo_K",HALPHA_T_WINDOW_K[1]),("T_hi_K",HALPHA_T_WINDOW_K[2]),
                          ("rate_cgs_factor",params.units.pres_cgs/params.units.time_cgs),
                          ("n_cells",s.n_cells),("n_positive",s.n_positive),("n_cold",s.n_cold),
                          ("clipped_all",s.clipped_all),("clipped_cold",s.clipped_cold),
                          ("fit_method","unbinned OLS log10(visc) on log10(ohm); equal cell weights; all positive cold cells"))
                a[k]=v
            end
            for (k,v) in pairs(fit); a["fit_"*String(k)]=v; end
            f["edges"] = 10.0 .^ collect(range(HEATING_LOG_RANGE...;length=HEATING_NBINS+1))
            f["H_all"]=s.all; f["H_cold"]=s.cold
            for k in fieldnames(HeatingBinMoments)
                f["cold_moments/"*String(k)] = getfield(s.bins,k)
            end
        end
        mv(tmp,out;force=true)
    finally
        isfile(tmp) && rm(tmp)
    end
    @info "wrote joint heating: $out; cold cells=$(s.n_cold), slope=$(fit.slope), R²=$(fit.r2)"
    return out
end

"""The `--stage reduce` body of make_all.jl."""
function reduce_all(cfg; force::Bool = false)
    if snapshot_maps_only(cfg)
        reduce_snapshot_maps(snapshot_maps_run(cfg); force = force)
        return nothing
    end
    if cfg.figs == ["HEATING_CORRELATION"]
        get(cfg,:slices_only,false) && error("Heating correlations require volume data, not --slices-only.")
        reduce_heating_correlation(cfg.run; force=force)
        return nothing
    end
    reduce_run(cfg.run; force = force)
    if isempty(cfg.figs) || "HEATING_CORRELATION" in cfg.figs
        reduce_heating_correlation(cfg.run; force=force)
    end
    # The production map source has a separate midplane-only reduction.
    if includes_snapshot_maps(cfg) && snapshot_maps_run(cfg) != cfg.run
        reduce_snapshot_maps(snapshot_maps_run(cfg); force = force)
    end
    for r in resolve_runs(SPECTRA_RUNS; production = cfg.production)
        r == cfg.run && continue          # already fully reduced above
        reduce_last_snapshot(r; force = force)
    end
    # Survey histories need only run-level products; existing caches can be reused without raw data.
    for r in HISTORY_RUNS
        if history_available(r)
            reduce_history(r; force = force)
        elseif force || !isfile(run_cache_path(r))
            msg = "history run unavailable under $(data_root()): $r (a fresh reduction with --force requires raw history data)"
            cfg.production ? error("PRODUCTION mode: " * msg) : @warn "SKIPPING — " * msg
        end
    end
    # Missing supplementary restart histories warn rather than blocking unrelated figures.
    for r in CONV_HISTORY_RUNS
        if history_available(r)
            reduce_history(r; force = force)
        elseif !isfile(run_cache_path(r))
            @warn "no history for $r — the convergence fraction panel needs the paired history cache"
        end
    end

    unl = unlisted_history_runs()
    isempty(unl) || @warn "512³ survey run(s) present but not in HISTORY_RUNS: $(join(unl, ", "))"
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    configure_runtime()
    cfg = parse_cli()
    banner(cfg)
    reduce_all(cfg; force = cfg.force)
end
