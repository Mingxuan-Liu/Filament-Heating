# Read reduced products without opening simulation snapshots.

if !@isdefined(_CACHE_IO_LOADED)
const _CACHE_IO_LOADED = true

include(joinpath(@__DIR__, "runs.jl"))
using HDF5
include(joinpath(@__DIR__, "heating_statistics.jl"))

"""Require an existing cache file and report the reduction command if it is missing."""
function _need(path::AbstractString, what::AbstractString)
    isfile(path) && return path
    error("""
          Missing $what:
              $path
          Reduce it first:
              julia --project=. -t auto production/reduce.jl --run <NAME>
          """)
end

"""Read run metadata, the run’s cooling table, histories, and cached snapshot index."""
function run_cache(run_name::AbstractString)
    path = _need(run_cache_path(run_name), "run-level cache for \"$run_name\"")
    h5open(path, "r") do fid
        v = get(attrs(fid), "schema_version", -1)
        v == CACHE_SCHEMA_VERSION ||
            error("$path was written by cache schema v$v but this code expects " *
                  "v$CACHE_SCHEMA_VERSION — re-run reduce.jl.")
        attr = Dict{String,Any}(k => read_attribute(fid, k) for k in keys(attrs(fid)))
        cooling = (T = read(fid, "cooling/T"), Lambda = read(fid, "cooling/Lambda"))
        hstkeys = haskey(fid, "hst") ? keys(fid["hst"]) : String[]
        hst = NamedTuple(Symbol(k) => read(fid, "hst/$k") for k in hstkeys)
        snaps = (index  = read(fid, "snaps/index"),
                 t_code = read(fid, "snaps/t_code"),
                 t_eddy = read(fid, "snaps/t_eddy"))
        return (run = String(run_name), path = path, attr = attr,
                cooling = cooling, hst = hst, snaps = snaps)
    end
end

"""Read one snapshot’s reduced products. Absent optional groups return `nothing`.
Profiles are indexed by weighting and quantity and contain `(T, v, lo, hi)`."""
function snap_cache(run_name::AbstractString, index::Integer)
    path = _need(snap_cache_path(run_name, index),
                 "snapshot cache for \"$run_name\" index $index")
    h5open(path, "r") do fid
        attr = Dict{String,Any}(k => read_attribute(fid, k) for k in keys(attrs(fid)))

        slices = haskey(fid, "slices") ?
            NamedTuple(Symbol(k) => read(fid, "slices/$k") for k in keys(fid["slices"])) : nothing

        profiles = nothing
        if haskey(fid, "profiles")
            profiles = Dict{Symbol,Dict{Symbol,NamedTuple}}()
            for m in keys(fid["profiles"])
                g  = fid["profiles/$m"]
                T  = read(fid, "profiles/$m/T")
                d  = Dict{Symbol,NamedTuple}()
                for q in keys(g)
                    (q == "T" || endswith(q, "_lo") || endswith(q, "_hi")) && continue
                    lo = haskey(g, "$(q)_lo") ? read(fid, "profiles/$m/$(q)_lo") : fill(NaN, length(T))
                    hi = haskey(g, "$(q)_hi") ? read(fid, "profiles/$m/$(q)_hi") : fill(NaN, length(T))
                    d[Symbol(q)] = (T = T, v = read(fid, "profiles/$m/$q"), lo = lo, hi = hi)
                end
                profiles[Symbol(m)] = d
            end
        end

        spectra = haskey(fid, "spectra") ?
            NamedTuple(Symbol(k) => read(fid, "spectra/$k") for k in keys(fid["spectra"])) : nothing
        phase = haskey(fid, "phase") ?
            NamedTuple(Symbol(k) => read(fid, "phase/$k") for k in keys(fid["phase"])) : nothing

        return (run = String(run_name), index = Int(index), path = path, attr = attr,
                t_eddy = Float64(attr["t_eddy"]), t_code = Float64(attr["t_code"]),
                slices = slices, profiles = profiles, spectra = spectra, phase = phase)
    end
end

"""Load the run’s cached snapshot sequence in recorded chronological order."""
function production_series(run_name::AbstractString)
    rc = run_cache(run_name)
    return [snap_cache(run_name, i) for i in rc.snaps.index]
end

"""Read the latest snapshot listed in the run cache."""
function last_snapshot_cache(run_name::AbstractString)
    rc = run_cache(run_name)
    isempty(rc.snaps.index) && error("""
          The cache for "$run_name" holds NO snapshot: its run.h5 was written by a
          history-only reduction (`reduce_history`), which records the `.hst` and the
          athinput scalars and nothing else. The 512³ survey is in both HISTORY_RUNS and
          SPECTRA_RUNS, so this is the state of a machine that has reduced the histories
          but not the snapshots.
          Reduce one: julia --project=. -t auto production/reduce.jl --run $run_name
          """)
    return snap_cache(run_name, last(rc.snaps.index))
end

"""Return whether the run cache contains any snapshots; a history-only cache does not."""
function has_snapshot_cache(run_name::AbstractString)
    isfile(run_cache_path(run_name)) || return false
    try
        return !isempty(run_cache(run_name).snaps.index)
    catch
        return false          # unreadable or stale-schema cache: not usable either way
    end
end

"""Read thermostat parameters from cached attributes without requiring the input deck."""
function cached_heat_params(run_name::AbstractString)
    a = run_cache(run_name).attr
    get_or(k, d) = (haskey(a, k) && isfinite(Float64(a[k]))) ? Float64(a[k]) : d
    return (dedt_heat_cgs = get_or("dedt_heat_cgs", NaN),
            tcut_frac     = get_or("heat_tcut_frac", 0.0),
            tcut_width    = max(get_or("heat_tcut_width", 0.01), 1.0e-12),
            dedt          = get_or("dedt", NaN))
end

"""Read a temperature-binned quantity for the requested weighting as `(T, v, lo, hi)`."""
function prof(snap, method::Symbol, q::Symbol)
    snap.profiles === nothing &&
        error("$(basename(snap.path)) holds no profiles — reduce it with kinds including :profiles.")
    haskey(snap.profiles, method) ||
        error("$(basename(snap.path)) has no :$method weighting (have: $(collect(keys(snap.profiles)))).")
    d = snap.profiles[method]
    haskey(d, q) || error("$(basename(snap.path)) [$method] has no :$q (have: $(sort(collect(keys(d)))))")
    return d[q]
end

"""Retain pairs whose coordinates are finite and positive for logarithmic plotting."""
function finite_pairs(x, y)
    keep = findall(i -> isfinite(x[i]) && isfinite(y[i]) && x[i] > 0 && y[i] > 0, eachindex(x, y))
    return (Float64.(x[keep]), Float64.(y[keep]))
end

"""Return a decade-rounded positive data range for checking shared display limits."""
function data_span(vals...)
    lo, hi = Inf, -Inf
    for v in vals, x in v
        (isfinite(x) && x > 0) || continue
        lo = min(lo, Float64(x)); hi = max(hi, Float64(x))
    end
    isfinite(lo) || return (1.0, 10.0)
    return (10.0^floor(log10(lo)), 10.0^ceil(log10(hi)))
end

"""Read the independent joint-heating cache without opening any simulation fields."""
function heating_correlation_cache(run_name::AbstractString)
    path = joinpath(run_cache_dir(run_name), "heating_correlation.h5")
    isfile(path) || error("Missing joint-heating cache: $path. Run production/reduce.jl --run $run_name --figs heating_correlation (one snapshot, streamed).")
    h5open(path, "r") do f
        a = Dict{String,Any}(k => read_attribute(f,k) for k in keys(attrs(f)))
        get(a, "heating_schema_version", -1) == HEATING_CACHE_VERSION || error("Stale heating cache: $path. Re-run production/reduce.jl --run $run_name --figs heating_correlation to add unbinned cold-core statistics.")
        get(a, "run", "") == run_name || error("Heating cache run mismatch: $path")
        moments = HeatingBinMoments((read(f,"cold_moments/"*String(k)) for k in fieldnames(HeatingBinMoments))...)
        return (; path, attr=a, edges=read(f,"edges"), H_all=read(f,"H_all"),
                H_cold=read(f,"H_cold"), cold_moments=moments)
    end
end

end # _CACHE_IO_LOADED
