# Emissivity tables and per-cell Halpha/soft-X-ray emission.
# All table coefficients are per fixed-composition n_e n_H in erg cm^3 s^-1.
# Volumetric emissivity is NE_NH_PER_NTOT2 * n_tot^2 * Lambda(T),
# using the composition and unit conversions from parameters.jl.
#
# Ionization is already folded into each table coefficient as
# [chi(T)/chi_FI] * Lambda_atomic, where chi = n_e/n_H and
# chi_FI = MU_H/MU_E. Do not apply this factor a second time.
# The density conversion uses units.n_cgs; temperature uses units.temp_cgs.
# Table interpolation clamps below its minimum temperature when configured.

using Printf
using SHA
using TOML

if !@isdefined(_FILE_READER_LOADED)
    include("file_reader.jl")
    const _FILE_READER_LOADED = true
end
if !@isdefined(_PARAMETERS_LOADED)
    include("parameters.jl")
    const _PARAMETERS_LOADED = true
end
if !@isdefined(_FIELD_DERIVER_LOADED)
    include("field_deriver.jl")
    const _FIELD_DERIVER_LOADED = true
end

# Emissivity table: reader + interpolation

"""
    EmissivityTable

One generated emissivity table (see `tools/make_emissivity_tables.py`).

Fields
- `path`      : file it was read from
- `meta`      : the `# key : value` provenance header, as a `Dict{String,String}`
- `colnames`  : data column names, `colnames[1] == "T_K"`
- `T_K`       : temperature grid [K], strictly ascending
- `logT`      : `log10.(T_K)`, cached for interpolation
- `cols`      : `name => values` for every non-temperature column
- `uniform_dlogT` : the constant `Δlog10 T` if the grid is uniform (it is, by
  construction), else `NaN`.  A uniform grid buys an O(1) bracket lookup, which
  matters when interpolating 16.8 million cells.
"""
struct EmissivityTable
    path::String
    meta::Dict{String,String}
    colnames::Vector{String}
    T_K::Vector{Float64}
    logT::Vector{Float64}
    cols::Dict{String,Vector{Float64}}
    uniform_dlogT::Float64
end

"""
    read_emissivity_table(path) -> EmissivityTable

Read a generated emissivity table.  Comment lines of the form `# key : value`
become `meta` entries (the provenance block); the LAST comment line before the
data is taken as the column-name row.

Validated on read: ascending, strictly positive temperature grid; at least two
rows; a column count matching the header; and finite values everywhere.  A
malformed table is a loud error, never a silently-truncated read.
"""
function read_emissivity_table(path::AbstractString)
    isfile(path) || error("Emissivity table not found: $path\n" *
                          "Generate it once with:  julia --project=. tools/make_emissivity_tables.jl")
    meta = Dict{String,String}()
    colnames = String[]
    rows = Vector{Float64}[]
    last_comment = ""
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        if startswith(s, "#")
            body = strip(lstrip(s, ['#', ' ']))
            last_comment = body
            m = match(r"^([A-Za-z0-9_]+)\s*:\s*(.*)$", body)
            m !== nothing && (meta[m.captures[1]] = strip(m.captures[2]))
            continue
        end
        if isempty(colnames)
            colnames = String.(split(last_comment))
        end
        push!(rows, parse.(Float64, split(s)))
    end
    isempty(rows) && error("No data rows in $path")
    ncol = length(rows[1])
    length(colnames) == ncol || error(
        "$path: column-name row has $(length(colnames)) names but the data has $ncol columns " *
        "(names parsed from \"$(join(colnames, ' '))\")")
    all(r -> length(r) == ncol, rows) || error("$path: ragged data rows")

    data = reduce(hcat, rows)                    # (ncol, nrow)
    T = data[1, :]
    issorted(T) && all(>(0), T) || error("$path: temperature column must be ascending and positive")
    length(T) >= 2 || error("$path: needs at least two rows")
    cols = Dict{String,Vector{Float64}}()
    for j in 2:ncol
        v = data[j, :]
        all(isfinite, v) || error("$path: non-finite values in column $(colnames[j])")
        cols[colnames[j]] = v
    end

    logT = log10.(T)
    dl = diff(logT)
    # Rounded table nodes need not be exactly uniform; _bracket corrects the estimate.
    uniform = maximum(abs.(dl .- dl[1])) < 1e-6 * abs(dl[1]) ? dl[1] : NaN

    return EmissivityTable(String(path), meta, colnames, T, logT, cols, uniform)
end

"""
    table_columns(tab) -> Vector{String}

Names of the interpolatable (non-temperature) columns.
"""
table_columns(tab::EmissivityTable) = sort(collect(keys(tab.cols)))

"""
    _bracket(tab, logTq) -> i

Index `i` with `tab.logT[i] <= logTq <= tab.logT[i+1]`. O(1) on the uniform grid
the generator writes, O(log n) otherwise.
"""
@inline function _bracket(tab::EmissivityTable, logTq::Float64)
    n = length(tab.logT)
    i = if isfinite(tab.uniform_dlogT)
        clamp(floor(Int, (logTq - tab.logT[1]) / tab.uniform_dlogT) + 1, 1, n - 1)
    else
        clamp(searchsortedlast(tab.logT, logTq), 1, n - 1)
    end
    # Correct the estimated bracket for rounding in tabulated temperature nodes.
    while i > 1 && logTq < tab.logT[i]
        i -= 1
    end
    while i < n - 1 && logTq > tab.logT[i + 1]
        i += 1
    end
    return i
end

"""
    interp_emissivity(tab, T_K, column; clamp_below=true) -> Float64

Interpolate `column` of `tab` at temperature `T_K` [K].

Interpolation is **linear in (log10 T, log10 value)** — i.e. a power law between
nodes, which is monotone and reproduces tabulated nodes exactly. Where either
bracketing value is non-positive (the soft-band emissivity underflows to 0 below
~1e5 K; the collisional H-alpha channel is exactly 0 once x_HII = 1) it falls
back to linear-in-value, which is still monotone, still exact at nodes, and
cannot produce a negative emissivity.

Out-of-range handling is deliberately asymmetric (task.md §A2 / §4):
- **Below** `T_K[1]`: CLAMP to the first row when `clamp_below` (the default).
  This is a modelling choice, not physics — the filament floor gas sits below
  1e4 K and we are asserting that it radiates H-alpha like 1e4 K gas. The
  generator prints how much that over-states the true rate; see PROGRESS.md.
- **Above** `T_K[end]`: hard error. Nothing in the box should be at 1e9 K, and
  silently extrapolating a line-dominated emissivity is how wrong answers get
  published.
"""
function interp_emissivity(tab::EmissivityTable, T_K::Real, column::AbstractString;
                           clamp_below::Bool = true)
    y = get(tab.cols, column) do
        error("Column \"$column\" not in $(tab.path); available: $(join(table_columns(tab), ", "))")
    end
    T = Float64(T_K)
    (isfinite(T) && T > 0) || error("Non-positive / non-finite temperature $T_K K queried in $(tab.path)")
    if T <= tab.T_K[1]
        clamp_below || error("T = $T K below the table floor $(tab.T_K[1]) K in $(tab.path) " *
                             "(clamp_below = false)")
        return y[1]
    end
    T > tab.T_K[end] && error(
        "T = $T K above the table ceiling $(tab.T_K[end]) K in $(tab.path). Refusing to " *
        "extrapolate an emissivity table in temperature (task.md §4).")

    lq = log10(T)
    i = _bracket(tab, lq)
    # Without this, log10 -> interpolate -> exp10 round-trips a node value to
    # within a few ulp instead of returning it unchanged.
    T == tab.T_K[i] && return y[i]
    T == tab.T_K[i+1] && return y[i+1]
    t = (lq - tab.logT[i]) / (tab.logT[i+1] - tab.logT[i])
    y1, y2 = y[i], y[i+1]
    if y1 > 0 && y2 > 0
        return exp10(log10(y1) + t * (log10(y2) - log10(y1)))
    end
    return y1 + t * (y2 - y1)
end

"""
    interp_emissivity!(out, tab, T_K, column; clamp_below=true) -> out

In-place, allocation-free version of [`interp_emissivity`](@ref) over an array of
temperatures. `out` and `T_K` must have the same shape.
"""
function interp_emissivity!(out::AbstractArray{Float64}, tab::EmissivityTable,
                            T_K::AbstractArray, column::AbstractString;
                            clamp_below::Bool = true)
    size(out) == size(T_K) || error("interp_emissivity!: shape mismatch $(size(out)) vs $(size(T_K))")
    @inbounds for i in eachindex(T_K)
        out[i] = interp_emissivity(tab, T_K[i], column; clamp_below = clamp_below)
    end
    return out
end

"""
    athinput_get(params, block, key, default = nothing) -> Any

Read `<block>/key` from a parsed athinput.

`read_athinput` promotes only a handful of parameters to the top level of
`params.raw`; everything else stays inside its block dict, so block-qualified
access is the only safe way to reach `<problem>/dedt_heat_cgs`,
`<cooling>/start_cooling_time`, `<output1>/dt` and so on. A missing entry returns
`default` rather than throwing — an athinput that omits an optional parameter is
a valid athinput, and `dedt_heat_cgs` is absent from every run made before the
thermostat existed.
"""
function athinput_get(params, block::AbstractString, key::AbstractString, default = nothing)
    b = get(params.raw, block, nothing)
    b isa AbstractDict || return default
    return get(b, key, default)
end

# Configuration

"""
    EmissionConfig

`emission_config.toml`, parsed, together with the SHA256 of the file it came
from. Every product the pipeline writes carries `hash` so a figure or an HDF5
can always be traced back to the settings that made it.
"""
struct EmissionConfig
    path::String
    hash::String
    d::Dict{String,Any}
end

Base.getindex(cfg::EmissionConfig, k::AbstractString) = cfg.d[k]
Base.haskey(cfg::EmissionConfig, k::AbstractString) = haskey(cfg.d, k)

"""
    load_emission_config(path = "emission_config.toml") -> EmissionConfig
"""
function load_emission_config(path::AbstractString = joinpath(@__DIR__, "emission_config.toml"))
    isfile(path) || error("Config not found: $path")
    h = bytes2hex(open(sha256, path))
    return EmissionConfig(String(path), h, TOML.parsefile(path))
end

"""
    config_short(cfg) -> String

First 12 hex characters of the config hash — what goes in figure captions and
filenames.
"""
config_short(cfg::EmissionConfig) = cfg.hash[1:12]

# Table bundle

"""
    EmissionTables

The tables one analysis run needs, with the H-alpha prescription already
resolved.

- `xray`       : Lambda_X in the configured band
- `halpha`     : gamma_Halpha under `prescription`
- `prescription` : `"schure_fi"` (fiducial) or `"ionized"` (bracket)
- `apec_check` : APEC's own CIE H-alpha, for validation figures only (`nothing`
                 if the file is absent)
- `cooling`    : the simulation's OWN cooling table, read from the job directory.
                 Kept in the bundle because the A3 consistency check and the
                 §E cooling diagnostics must use the table the run actually
                 used, not a stand-in.
"""
struct EmissionTables
    xray::EmissivityTable
    halpha::EmissivityTable
    prescription::String
    apec_check::Union{Nothing,EmissivityTable}
    cooling::Union{Nothing,Dict}
end

"""
    load_emission_tables(cfg; prescription=nothing, job_dir=nothing, repo=…) -> EmissionTables

Load the X-ray and H-alpha tables named by `cfg`. `prescription` overrides
`cfg["halpha"]["prescription"]` (that override is how the sensitivity calculation
switches prescriptions without touching code). When `job_dir` is given the run's
own cooling table is read too.

Asserts that the H-alpha tables were generated with the same `E_Halpha_erg` the
config declares — the one physical constant duplicated across the Julia/Python
boundary, so it is checked rather than trusted.
"""
function load_emission_tables(cfg::EmissionConfig; prescription = nothing,
                              job_dir = nothing,
                              repo::AbstractString = dirname(cfg.path))
    ha = cfg["halpha"]
    presc = String(prescription === nothing ? ha["prescription"] : prescription)
    presc in ("schure_fi", "ionized") ||
        error("Unknown H-alpha prescription \"$presc\"; expected \"schure_fi\" or \"ionized\"")

    abspath_of(p) = isabspath(p) ? String(p) : joinpath(repo, String(p))

    xray = read_emissivity_table(abspath_of(cfg["xray"]["table"]))
    halpha = read_emissivity_table(abspath_of(
        presc == "schure_fi" ? ha["table_fiducial"] : ha["table_bracket"]))

    # The generator writes "E_Halpha : 3.02690e-12 erg  (hc / 6562.8 A)".
    E_cfg = Float64(ha["E_Halpha_erg"])
    if haskey(halpha.meta, "E_Halpha")
        E_tab = parse(Float64, first(split(halpha.meta["E_Halpha"])))
        isapprox(E_tab, E_cfg; rtol = 1e-4) || error(
            "E_Halpha mismatch: config says $E_cfg erg, $(halpha.path) was generated with " *
            "$E_tab erg. Regenerate the tables (julia --project=. tools/make_emissivity_tables.jl).")
    end
    # A table generated from a DIFFERENT config is not an error (band edges and
    # seeds do not affect it), but it should be visible.
    if get(halpha.meta, "config_hash", cfg.hash) != cfg.hash
        @warn "H-alpha table was generated from a different emission_config.toml" *
              " (table $(halpha.meta["config_hash"][1:12]) vs current $(config_short(cfg)));" *
              " regenerate if the [tables]/[xray]/[halpha] blocks changed." maxlog=1
    end

    apec_path = abspath_of(get(ha, "table_apec_check", ""))
    apec = isfile(apec_path) ? read_emissivity_table(apec_path) : nothing

    cool = job_dir === nothing ? nothing : read_cool_table(find_cool_table(job_dir))
    return EmissionTables(xray, halpha, presc, apec, cool)
end

# per-cell emissivity evaluation

"""
    temperature_cgs(rho, press, params) -> Array{Float64}

Gas temperature in K from the code-unit primitives, by exactly the route the
solver and the rest of the pipeline use: `T_code = press / rho`
(`field_deriver.jl::temperature`, the Athena++ ideal-gas EOS in code units),
then `T_K = T_code * params.units.temp_cgs`.
"""
temperature_cgs(rho::AbstractArray, press::AbstractArray, params) =
    Float64.(temperature(rho, press)) .* params.units.temp_cgs

"""
    n_tot_cgs(rho, params) -> Array{Float64}

Total number density [cm^-3] from the code density: `n_tot = rho * units.n_cgs`
(the pgen defines `unit_rho = unit_n * amu * mu`, so code density IS number
density in units of `unit_n`).
"""
n_tot_cgs(rho::AbstractArray, params) = Float64.(rho) .* params.units.n_cgs

"""
    ne_nH_cgs(rho, params) -> Array{Float64}

`n_e n_H` [cm^-6] at the fixed fully-ionised composition, i.e.
`NE_NH_PER_NTOT2 * n_tot^2` with the constant imported from parameters.jl. This
is the same prefactor `cooling_rate_cgs` applies; it is never re-derived here.
"""
ne_nH_cgs(rho::AbstractArray, params) = NE_NH_PER_NTOT2 .* n_tot_cgs(rho, params) .^ 2

"""
    emissivity(rho, press, tab, params; column, clamp_below=true) -> Array{Float64}

Volumetric emissivity `eps = n_e n_H * Lambda(T)` [erg cm^-3 s^-1] on the grid of
`rho`/`press` (code units).

`tab` is an [`EmissivityTable`](@ref) and `column` picks which of its columns to
use — `"Lambda_band"` for the soft X-ray band, `"gamma_total"` for H-alpha.

Works on the `Float32` arrays `read_hdf5` returns and allocates exactly one
`Float64` output array (plus the two intermediates); at 256^3 that is ~134 MB
per call.
"""
function emissivity(rho::AbstractArray, press::AbstractArray, tab::EmissivityTable, params;
                    column::AbstractString, clamp_below::Bool = true)
    size(rho) == size(press) || error("emissivity: rho and press shapes differ")
    out = Array{Float64}(undef, size(rho))
    ncgs = params.units.n_cgs
    Tcgs = params.units.temp_cgs
    @inbounds for i in eachindex(rho)
        r = Float64(rho[i])
        T = (Float64(press[i]) / r) * Tcgs
        n = r * ncgs
        out[i] = NE_NH_PER_NTOT2 * n * n *
                 interp_emissivity(tab, T, column; clamp_below = clamp_below)
    end
    return out
end

"""
    emissivity(snapshot::Dict, tab, params; kwargs...) -> Array{Float64}

Convenience overload taking a `read_hdf5` snapshot dictionary.
"""
emissivity(data::Dict, tab::EmissivityTable, params; kwargs...) =
    emissivity(data["rho"], data["press"], tab, params; kwargs...)

"""
    cooling_emissivity(rho, press, cool_table, params) -> Array{Float64}

The bolometric radiative cooling rate `n_e n_H Lambda_Schure(T)` [erg cm^-3 s^-1]
built from the simulation's OWN cooling table, via `interp_cool_table` and
`cooling_rate_cgs` (both from the existing pipeline).

This is the reference the A3 consistency check compares `emissivity(...)`
against: two independent code paths, one table, so they must agree to round-off.
"""
function cooling_emissivity(rho::AbstractArray, press::AbstractArray, cool_table::Dict, params)
    out = Array{Float64}(undef, size(rho))
    ncgs = params.units.n_cgs
    Tcgs = params.units.temp_cgs
    # Hoist the columns out of the loop and use the 3-arg, type-stable form of
    # `interp_cool_table`: the Dict wrapper re-hashes string keys on every call,
    # which is the documented source of the 1024³ allocation storm.
    Tt = cool_table["T"]::Vector{Float64}
    Λt = cool_table["Lambda"]::Vector{Float64}
    @inbounds for i in eachindex(rho)
        r = Float64(rho[i])
        T = (Float64(press[i]) / r) * Tcgs
        out[i] = cooling_rate_cgs(r * ncgs, interp_cool_table(Tt, Λt, T))
    end
    return out
end

"""
    schure_as_emissivity_table(cool_table) -> EmissivityTable

Wrap the simulation's cooling table (from `read_cool_table`) as an
[`EmissivityTable`](@ref) with a `"Lambda"` column, so the bolometric Schure
curve can go through the *same* `emissivity(...)` code path as the X-ray and
H-alpha tables. Used by the A3 cross-check and by the band-vs-bolometric
validation figure.
"""
function schure_as_emissivity_table(cool_table::Dict)
    T = Float64.(cool_table["T"])
    Λ = Float64.(cool_table["Lambda"])
    p = sortperm(T)
    T, Λ = T[p], Λ[p]
    logT = log10.(T)
    dl = diff(logT)
    uniform = maximum(abs.(dl .- dl[1])) < 1e-9 * abs(dl[1]) ? dl[1] : NaN
    return EmissivityTable("<cooling table>", Dict("quantity" => "Lambda_bol (simulation cooling table)"),
                           ["T_K", "Lambda"], T, logT, Dict("Lambda" => Λ), uniform)
end
