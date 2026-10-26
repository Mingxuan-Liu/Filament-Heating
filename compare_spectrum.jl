# Compare spectra, conditional profiles, and history-based dissipation
# across simulations. History statistics preserve each run's fresh/restart
# averaging window and report temporal scatter.

include("parameters.jl")
include("field_deriver.jl")
include("file_reader.jl")
include("smoothie.jl")

using CairoMakie
using PDFmerger
using DataInterpolations
using Printf
using SHA: sha256
using Statistics: mean, std
using OhMyThreads: tmap

CairoMakie.activate!()

# Run-series colours & legend labels (multi-run comparison, any number of runs)

# Sequential run colors, clipped at the pale end for visibility on white.
const SERIES_CMAP   = :batlow
const SERIES_CRANGE = (0.0, 0.85)   # (dark … bright); the bright end encodes low-η

# Hα-emitting temperature window [K] labelling the "window" column of pages 5–7. The mask
# itself lives in the pgen (`halpha_T_lo_K` / `halpha_T_hi_K` in resistive_TI.cpp, whose
# defaults are these values), since the ratios are now measured in situ, not post-hoc.
# Matches the pipeline-wide convention (skin_analysis.jl, heating_correlation.jl).
const HALPHA_T_WINDOW_K = (8.0e3, 3.0e4)

# The FIXED y-limits of the dissipation-ratio panels on pages 5–6 (`HEAT_RATIO_YLIMS`) live in
# file_reader.jl, next to the `.hst` columns they bound, because diagnosis.jl's history page
# plots the same ratio and the two reports must be readable against each other.

# Average fresh histories after two elapsed eddy times; average restart
# histories over their last two thirds. A fresh history shorter than the
# spin-up threshold has no saturated measurement.
const DISS_AVG_SPINUP_TEDDY = 2.0
const DISS_AVG_LAST_FRAC    = 2 / 3

# Treat records starting within this fraction of an eddy time of zero as fresh.
const DISS_FRESH_T0_TOL_TEDDY = 0.05

# Displayed errors are this multiple of the sample standard deviation.
# The estimator returns 1-sigma temporal scatter, not uncertainty on the mean.
const DISS_ERR_NSIGMA = 3

"""
    longest_common_prefix(strs) → String

Longest common leading substring of `strs`, used to trim the shared run-name stem
in the table (e.g. "resistive_TI_512_schure" → "512_schure"). Empty if none.
"""
function longest_common_prefix(strs::AbstractVector{<:AbstractString})
    isempty(strs) && return ""
    p = String(first(strs))
    for s in strs
        k = 0
        for (a, b) in zip(p, s)
            a == b || break
            k += 1
        end
        p = p[1:k]
        isempty(p) && break
    end
    return p
end

"""
    eta_label(eta) → LaTeXString

Compact LaTeX legend label for a resistivity value, e.g. `L"η = 10^{-3}"` or
`L"η = 5×10^{-4}"` (the mantissa is dropped when ≈ 1).
"""
function eta_label(eta::Real)
    (!isfinite(eta) || eta <= 0) && return L"\eta = \mathrm{n/a}"
    is_ideal_diffusivity(eta)    && return L"\mathrm{Ideal}"   # η floored from 0 (ideal run)
    e = floor(Int, log10(eta))
    m = eta / 10.0^e
    return isapprox(m, 1.0; atol = 5e-2) ? L"\eta = 10^{%$e}" :
                                           L"\eta = %$(round(m, digits = 2))\times 10^{%$e}"
end

"""
    res_label(nx) → LaTeXString

Compact LaTeX legend label for a run's linear resolution, e.g. `L"256^3"`.
"""
res_label(nx::Integer) = L"%$(Int(nx))^3"

"""
    run_series(run_names, params_list, mode) → (; colors, labels, order)

Assign one categorical colour and one legend label to each run, plus a legend
display `order`, according to the comparison `mode`:

- `:normal` — colours sampled from `SERIES_CMAP` in listed order; labels are the
  run names; legend in listed order.
- `:eta`    — colours encode `η_ohm` (brighter ⇒ lower η; mapped in log space over
  `SERIES_CRANGE`); labels are the η values; legend ordered by ascending η.
- `:resolution` — colours encode the linear resolution `N` (brighter ⇒ finer; spaced by
  N-rank over `SERIES_CRANGE`); labels are `N³`; legend ordered by ascending N.

`colors[i]` / `labels[i]` correspond to run `i` in listed order (matching the data
arrays and the table columns); `order` is a permutation used only for the legend.
"""
function run_series(run_names::Vector{String}, params_list, mode::Symbol)
    n    = length(run_names)
    base = cgrad(SERIES_CMAP)
    if mode === :normal
        ts     = n <= 1 ? [first(SERIES_CRANGE)] : range(SERIES_CRANGE...; length = n)
        colors = [base[t] for t in ts]
        labels = [name for name in run_names]
        order  = collect(1:n)
    elseif mode === :eta
        etas     = Float64[p.eta_ohm for p in params_list]
        order    = sortperm(etas)                       # run indices, ascending η
        fst, lst = SERIES_CRANGE
        # Evenly-spaced CATEGORICAL colours in η-order: lowest η → brightest (lst),
        # highest η → darkest (fst). Spacing is by η-RANK, not by η magnitude, so every
        # curve is a distinct colour even when the η values cluster in log space (e.g.
        # 10⁻³ vs three values near 1.5×10⁻² would otherwise map to nearly the same
        # colour). The legend still reports each curve's true η.
        slots    = n <= 1 ? [lst] : collect(reverse(range(fst, lst; length = n)))  # rank → position
        rank     = invperm(order)                       # rank[i] = η-rank of run i
        colors   = [base[slots[rank[i]]] for i in 1:n]
        labels   = [eta_label(e) for e in etas]
    elseif mode === :resolution
        Ns       = Float64[p.nx1 for p in params_list]
        order    = sortperm(Ns)                         # run indices, ascending N (coarsest first)
        fst, lst = SERIES_CRANGE
        # Evenly-spaced CATEGORICAL colours in N-order: coarsest N → darkest (fst), finest N →
        # brightest (lst). Unlike the :eta branch the range is NOT reversed (there low η is bright;
        # here fine N is bright). Spacing is by N-RANK so every curve is a distinct colour.
        slots    = n <= 1 ? [lst] : collect(range(fst, lst; length = n))  # rank → position
        rank     = invperm(order)                       # rank[i] = N-rank of run i
        colors   = [base[slots[rank[i]]] for i in 1:n]
        labels   = [res_label(p.nx1) for p in params_list]
    else
        error("Unknown comparison_mode :$mode. Supported: :normal, :eta, :resolution.")
    end
    return (; colors, labels, order)
end

# Data loading

"""
    load_last_snapshot(job_dir::String) → (params, data, snap_filename)

Locate the simulation input file in `job_dir`, build a `SimulationParameters`,
then read the `.athdf` snapshot with the largest output index from the same
directory. Returns the params, the snapshot data dictionary, and the snapshot
filename (useful for logging / labelling).
"""
function load_last_snapshot(job_dir::String)
    # Input file
    input_files = filter(f -> startswith(f, "athinput"), readdir(job_dir))
    isempty(input_files) && error("No athinput.* file found in $job_dir")
    input_path  = joinpath(job_dir, first(input_files))
    params      = SimulationParameters(input_path; verbose=false)

    # Snapshot files
    athdf_files = filter(f -> endswith(f, ".athdf"), readdir(job_dir))
    isempty(athdf_files) && error("No .athdf files found in $job_dir")

    # Sort by output index extracted from `*.out2.NNNNN.athdf`
    indexed = NamedTuple{(:file, :idx), Tuple{String,Int}}[]
    for f in athdf_files
        m = match(r"\.(\d+)\.athdf$", f)
        m === nothing && continue
        push!(indexed, (file=f, idx=parse(Int, m.captures[1])))
    end
    isempty(indexed) && error("No `*.NNNNN.athdf` files in $job_dir")
    sort!(indexed, by = s -> s.idx)

    last_snap = indexed[end]
    println("  → last snapshot: $(last_snap.file)  (index $(last_snap.idx))")
    data = read_hdf5(joinpath(job_dir, last_snap.file))
    return params, data, last_snap.file
end

# Spectrum computation

"""
    compute_compensated_spectrum(params, data, energy::Symbol) → (kn, k^{5/3} E(k), kn_smooth, cEk_smooth)

Compute the isotropic energy spectrum (kinetic or magnetic) for the snapshot
in `data`. Returns both the raw (unsmoothed) compensated spectrum on the
shell-binning grid and a log-log spline-smoothed version. The compensation
factor uses the angular wavenumber `k`, not the mode number `kn`, matching
the convention in `diagnosis.jl::plot_spectrum`.
"""
function compute_compensated_spectrum(params, data, energy::Symbol)
    L_box  = params.Lx1
    k, Ek  = turb_spectrum(params, data, energy)
    kn     = k .* L_box ./ (2π)        # dimensionless mode number kL/(2π)
    cEk    = k .^ (5 / 3) .* Ek        # compensated spectrum
    kn_s, cEk_s = smooth_spectrum(kn, cEk)
    return kn, cEk, kn_s, cEk_s
end

"""
    ratio_on_common_grid(kn1, val1, kn2, val2; n_pts=128) → (kn_common, val2 ./ val1)

Interpolate two log-log spectra onto a shared logarithmic `kn` grid (the
overlap of `kn1` and `kn2`) using cubic splines in log-log space, then return
the pointwise ratio `val2 / val1` on that grid.

The compensation factor `k^{5/3}` cancels in the ratio, so this is equally
valid whether the inputs are raw or compensated spectra.
"""
function ratio_on_common_grid(kn1::AbstractVector, val1::AbstractVector,
                              kn2::AbstractVector, val2::AbstractVector;
                              n_pts::Int = 128)
    # Strict-positive mask (cubic spline in log-log can't take ≤0)
    m1 = (val1 .> 0) .& (kn1 .> 0)
    m2 = (val2 .> 0) .& (kn2 .> 0)
    (sum(m1) < 3 || sum(m2) < 3) && error("Not enough positive samples to interpolate spectra.")

    kn_lo = max(minimum(kn1[m1]), minimum(kn2[m2]))
    kn_hi = min(maximum(kn1[m1]), maximum(kn2[m2]))
    kn_lo < kn_hi || error("No overlap in k-ranges between the two runs.")

    cs1 = CubicSpline(log10.(val1[m1]), log10.(kn1[m1]))
    cs2 = CubicSpline(log10.(val2[m2]), log10.(kn2[m2]))

    log_kn = range(log10(kn_lo), log10(kn_hi); length = n_pts)
    v1     = 10 .^ cs1.(log_kn)
    v2     = 10 .^ cs2.(log_kn)
    return 10 .^ collect(log_kn), v2 ./ v1
end

# Page 1 — parameter-comparison table

"""
    parse_cooling_header(path::String) → Dict{String,Float64}

Extract the PPL-cooling parameters embedded as `# key = value [unit]` comments
in the header of an `icm_ppl_cooling.txt` table (as written by
`cooling_curve.jl`), e.g.

    # T0 = 2.00e+06 K, Lambda0 = 8.61e-23 erg cm^3 s^-1
    # alpha_lo = 4.0, alpha_hi = 20.0
    # xi = 100.0, heat_frac = 0.10

Returns every `key → value` pair found in the leading comment block. The regex
captures the leading numeric token of each value and ignores any trailing unit
string, so `Lambda0 = 8.61e-23 erg cm^3 s^-1` yields `8.61e-23`.
"""
function parse_cooling_header(path::String)
    out = Dict{String,Float64}()
    # key = number  (number may be integer / decimal / scientific); units after are ignored.
    pat = r"(\w+)\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            startswith(s, "#") || break          # comments are all at the top; stop at first data row
            for m in eachmatch(pat, s)
                out[m.captures[1]] = parse(Float64, m.captures[2])
            end
        end
    end
    return out
end

"""
    load_heatcool_params(job_dir::String) → Dict{String,Float64}

Collect the heating/cooling configuration for a run into a single flat dict:

- From the `athinput.*` `<problem>` block: `dedt` (OU driving rate),
  `dedt_heat_cgs` (uniform volume-heating rate), `heat_tcut_frac` /
  `heat_tcut_width` (tanh taper switching the heating off below ~frac·T₀),
  `delta_rho_amp` (initial density-perturbation amplitude), `tcorr`
  (OU correlation time).
- From `icm_ppl_cooling.txt`: every parameter in its comment header
  (`T0`, `Lambda0`, `alpha_lo/hi`, `T_cold/hot/lo/hi`, `xi`, `heat_frac`).

Keys absent from a given run are simply omitted (looked up later as `NaN`).
"""
function load_heatcool_params(job_dir::String)
    d = Dict{String,Float64}()

    # athinput heating / driving parameters
    input_files = filter(f -> startswith(f, "athinput"), readdir(job_dir))
    if !isempty(input_files)
        raw  = read_athinput(joinpath(job_dir, first(input_files)))
        prob = get(raw, "problem", Dict{String,Any}())
        for k in ("dedt", "dedt_heat_cgs", "heat_tcut_frac", "heat_tcut_width",
                  "delta_rho_amp", "tcorr")
            if haskey(prob, k)
                v = prob[k]
                (v isa Number) && (d[k] = Float64(v))
            end
        end
    end

    # cooling-table header comments (the lone *_cooling.txt; optional)
    cool_path = find_cool_table(job_dir; required = false)
    cool_path !== nothing && merge!(d, parse_cooling_header(cool_path))

    return d
end

# Row model for the comparison table. `kind` ∈ (:title, :rule, :section,
# :blank, :value); only `:value` rows with `compare = true` are reddened when
# the N formatted values are not all identical. `vals` holds one entry per run.
const _CmpRow = @NamedTuple{kind::Symbol, label::String, vals::Vector{String}, compare::Bool}

"""
    build_comparison_rows(run_names, params_list, hc_list) → Vector{_CmpRow}

Assemble the full ordered list of comparison rows (grid, initial state,
dissipation, heating/driving, cooling table) for `n_runs` runs. `params_list` and
`hc_list` (the dicts from [`load_heatcool_params`](@ref)) are parallel vectors in
listed order. Every parameter row is marked `compare = true`, so the renderer
reddens it whenever the runs are not all identical in that row. The column headers
are `run1 … runN`, and the "Run" info row shows each run's name with the shared
stem trimmed so it fits in a narrow column.
"""
function build_comparison_rows(run_names::Vector{String},
                               params_list::Vector{<:SimulationParameters},
                               hc_list::Vector{<:Dict})
    n = length(run_names)
    # Formatters (NaN / missing → "n/a")
    fnum(x) = isfinite(x) ? (@sprintf "%.4g" x) : "n/a"
    fsci(x) = isfinite(x) ? format_scientific(Float64(x)) : "n/a"
    cells_str(p) = string(p.nx1, " × ", p.nx2, " × ", p.nx3)
    gv(d, k) = get(d, k, NaN)            # heating/cooling lookup with missing → NaN

    pv(f) = String[f(p)  for p  in params_list]   # map a formatter over every run's params
    hv(f) = String[f(hc) for hc in hc_list]       # map a formatter over every run's hc dict

    valrow(label, vals)  = (kind = :value,   label = label, vals = vals,     compare = true)
    inforow(label, vals) = (kind = :value,   label = label, vals = vals,     compare = false)
    section(label)       = (kind = :section, label = label, vals = String[], compare = false)
    blank()              = (kind = :blank,   label = "",    vals = String[], compare = false)
    rule()               = (kind = :rule,    label = "",    vals = String[], compare = false)
    header()             = (kind = :title,   label = "Parameter",
                            vals = ["run$(i)" for i in 1:n], compare = false)

    # Trim the shared run-name stem so the "Run" row fits in narrow columns.
    stem  = longest_common_prefix(run_names)
    short = String[length(name) > length(stem) ? name[(length(stem) + 1):end] : name
                   for name in run_names]

    rows = _CmpRow[
        header(),
        rule(),
        inforow("Run" * (isempty(stem) ? "" : "  ($(stem)…)"), short),
        blank(),

        section("--- Grid ---"),
        valrow("Cells (nx1 × nx2 × nx3)", pv(cells_str)),
        valrow("Box length Lx1 [code]",   pv(p -> fnum(p.Lx1))),
        valrow("dx1 [code]",              pv(p -> fsci(p.dx1))),
        blank(),

        section("--- Initial state ---"),
        valrow("ρ₀ [code]",               pv(p -> fnum(p.rho0))),
        valrow("P₀ [code]",               pv(p -> fnum(p.pgas0))),
        valrow("β (plasma beta)",         pv(p -> fnum(p.beta))),
        valrow("γ (adiabatic index)",     pv(p -> fnum(p.gamma))),
        valrow("ρ₀ [g cm⁻³]",             pv(p -> fsci(p.rho0_cgs))),
        valrow("n₀ [cm⁻³]",               pv(p -> fsci(p.n0_cgs))),
        valrow("P₀ [erg cm⁻³]",           pv(p -> fsci(p.pgas0_cgs))),
        valrow("T₀ [K]",                  pv(p -> fsci(p.temp0_cgs))),
        blank(),

        section("--- Dissipation ---"),
        valrow("η_ohm  (resistivity)",    pv(p -> is_ideal_diffusivity(p.eta_ohm) ? "Ideal" : fsci(p.eta_ohm))),
        valrow("ν_iso  (viscosity)",      pv(p -> is_ideal_diffusivity(p.nu_iso)  ? "Ideal" : fsci(p.nu_iso))),
        valrow("κ_iso  (conductivity)",   pv(p -> fsci(p.kappa_iso))),
        valrow("S  (Lundquist)",          pv(p -> fsci(p.S_Lundquist))),
        valrow("Rm (magnetic Reynolds)",  pv(p -> fsci(p.Rm))),
        valrow("Re (kinetic Reynolds)",   pv(p -> fsci(p.Re))),
        valrow("Pm (magnetic Prandtl)",   pv(p -> fsci(p.Pm))),
        valrow("l_η [code]",              pv(p -> fsci(p.l_eta))),
        valrow("dx / l_η",                pv(p -> fnum(p.dx_over_l_eta))),
        blank(),

        section("--- Heating / driving (athinput) ---"),
        valrow("dedt (OU driving rate)",          hv(hc -> fnum(gv(hc, "dedt")))),
        valrow("dedt_heat_cgs [erg cm⁻³ s⁻¹]",    hv(hc -> fsci(gv(hc, "dedt_heat_cgs")))),
        valrow("heat_tcut_frac (taper mid, T/T₀)", hv(hc -> fnum(gv(hc, "heat_tcut_frac")))),
        valrow("heat_tcut_width (taper width)",    hv(hc -> fnum(gv(hc, "heat_tcut_width")))),
        valrow("δρ/ρ₀ amp (delta_rho_amp)",       hv(hc -> fnum(gv(hc, "delta_rho_amp")))),
        valrow("tcorr (OU corr. time) [code]",    hv(hc -> fnum(gv(hc, "tcorr")))),
        blank(),

        section("--- Cooling table ---"),
        valrow("T₀ [K]",                  hv(hc -> fsci(gv(hc, "T0")))),
        valrow("Λ₀ [erg cm³ s⁻¹]",        hv(hc -> fsci(gv(hc, "Lambda0")))),
        valrow("α_lo (low-T slope)",      hv(hc -> fnum(gv(hc, "alpha_lo")))),
        valrow("α_hi (high-T slope)",     hv(hc -> fnum(gv(hc, "alpha_hi")))),
        valrow("T_cold [K]",              hv(hc -> fsci(gv(hc, "T_cold")))),
        valrow("T_hot [K]",               hv(hc -> fsci(gv(hc, "T_hot")))),
        valrow("T_lo [K]",                hv(hc -> fsci(gv(hc, "T_lo")))),
        valrow("T_hi [K]",                hv(hc -> fsci(gv(hc, "T_hi")))),
        valrow("ξ (xi)",                  hv(hc -> fnum(gv(hc, "xi")))),
        valrow("heat_frac",               hv(hc -> fnum(gv(hc, "heat_frac")))),
    ]
    return rows
end

"""
    plot_comparison_table_page(rows; n_runs, colors, fontsize, …) → Figure

Render the structured comparison `rows` (from [`build_comparison_rows`](@ref)) as a
monospaced table with `n_runs` value columns. Each `:value` row whose formatted
entries are not all identical is drawn in **red** (label stays black), so changed
parameters are immediately visible. The page width grows with `n_runs` (each value
column keeps a fixed pixel stem) and the value font shrinks once many columns must
share the page. If `colors` is given (one per run), the `run1 … runN` header cells
are tinted with each run's series colour, tying the table columns to the plot curves.
Page height auto-scales with the row count.
"""
function plot_comparison_table_page(rows::Vector{<:NamedTuple};
                                    n_runs::Int,
                                    colors = nothing,
                                    fontsize::Int = 13,
                                    line_spacing::Float64 = 1.7,
                                    font::String = FONT_MONO,
                                    diff_color = :red,
                                    pad_top = 24, pad_bottom = 18)
    n       = length(rows)
    fs      = n_runs >= 5 ? max(10, fontsize - 2) : fontsize   # shrink for many columns
    row_px  = fontsize * line_spacing
    height  = round(Int, n * row_px + pad_top + pad_bottom)

    # Page width grows with n_runs so columns stay legible; the label column keeps a
    # fixed pixel stem and the value columns share the remainder of the width.
    label_px = 360
    col_px   = 165
    width    = label_px + n_runs * col_px

    x_label = 0.006
    x_data0 = label_px / width                                  # left edge of value region
    centers = [x_data0 + (j - 0.5) * (1 - x_data0) / n_runs for j in 1:n_runs]   # column centres

    fig = Figure(size = (width, height),
                 figure_padding = (12, 12, pad_bottom, pad_top),
                 fonts = (; regular = font, bold = font, italic = font, bold_italic = font))

    ax = Axis(fig[1, 1])
    hidedecorations!(ax)
    hidespines!(ax)
    xlims!(ax, 0, 1)
    ylims!(ax, 0, n)

    putL(x, y, s, col) = text!(ax, x, y; text = s, font = font, fontsize = fs,
                               align = (:left, :center), color = col)
    putC(x, y, s, col) = text!(ax, x, y; text = s, font = font, fontsize = fs,
                               align = (:center, :center), color = col)

    for (i, r) in enumerate(rows)
        y = n - i + 0.5                      # row 1 at top, row n at bottom
        if r.kind == :blank
            continue
        elseif r.kind == :rule
            lines!(ax, [0.0, 1.0], [y, y]; color = :black, linewidth = 1.5)
        elseif r.kind == :title
            putL(x_label, y, r.label, :black)
            for j in 1:n_runs
                putC(centers[j], y, r.vals[j], colors === nothing ? :black : colors[j])
            end
        elseif r.kind == :section
            putL(x_label, y, r.label, :gray25)
        else  # :value
            differ = r.compare && (length(unique(r.vals)) > 1)
            col    = differ ? diff_color : :black
            putL(x_label, y, r.label, :black)
            for j in 1:n_runs
                putC(centers[j], y, r.vals[j], col)
            end
        end
    end

    return fig
end

# Page 2 — 2×2 spectrum comparison figure

"""
    plot_spectrum_comparison(params_list, kin_specs, mag_specs, series; ref_idx) → Figure

Build the 2×2 spectrum-comparison figure for `n_runs` runs. `kin_specs[i]` /
`mag_specs[i]` are the `(kn, cE/cM, kn_s, cE_s/cM_s)` tuples from
[`compute_compensated_spectrum`](@ref) (raw shell-binned + smoothed). The left
column overlays the *smoothed* kinetic / magnetic spectra of every run; the right
column shows each non-reference run's spectrum ratioed to run `ref_idx` (default 1),
computed from the *unsmoothed* shell spectra (avoids stacking spline error twice).
Curve colours / legend come from `series` (see [`run_series`](@ref)); the legend is
drawn in `series.order`.
"""
function plot_spectrum_comparison(params_list::Vector{<:SimulationParameters},
                                  kin_specs::Vector, mag_specs::Vector, series;
                                  ref_idx::Int = 1)

    n      = length(params_list)
    colors = series.colors

    fontname        = FONT_SERIF   # bundled STIX Two Text (cluster-safe); see field_deriver.jl
    label_fontsize  = 16
    curve_width     = 3.0

    # x-axis range: extend to the FINEST (highest-resolution) Nyquist across the runs
    # so the best-resolved spectrum is shown in full — coarser runs simply end at
    # their own (lower) Nyquist rather than capping the whole axis.
    kn_min = 1.1
    kn_max = maximum(p.Lx1 / (1.3 * p.dx1) for p in params_list)

    function int_exp_tickformat(values)
        ["10" * superscript(round(Int, log10(v))) for v in values]
    end

    # Figure ---- (height reduced by 1/3: 800 → 533; extra width for the legend column)
    fig = Figure(size = (1340, 533),
                 figure_padding = (10, 20, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # Common axis decorations (log–log spectrum panels)
    spectrum_axis = (
        xscale = log10, yscale = log10,
        xgridvisible = false, ygridvisible = false,
        xticksmirrored = true, yticksmirrored = true,
        xticksize = -8, yticksize = -8,
        xminorticks = IntervalsBetween(9), yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorticksize = -6, yminorticksize = -6,
        xtickwidth = 1.5, ytickwidth = 1.5,
        xminortickwidth = 1.0, yminortickwidth = 1.0,
        spinewidth = 2.0,
        xtickformat = int_exp_tickformat, ytickformat = int_exp_tickformat,
        xlabelsize = label_fontsize, ylabelsize = label_fontsize,
        xlabelfont = fontname, ylabelfont = fontname,
        xticklabelfont = fontname, yticklabelfont = fontname,
    )

    # Log-x, log-y for the ratio panels (typical for spectrum ratios that can
    # span an order of magnitude). Reference line at y=1 marks agreement.
    ratio_axis = spectrum_axis

    # Axes
    ax_kin = Axis(fig[1, 1]; spectrum_axis...,
                  ylabel = L"k^{5/3} E(k)", xticklabelsvisible = false)
    ax_mag = Axis(fig[2, 1]; spectrum_axis...,
                  xlabel = L"kL/2\pi", ylabel = L"k^{5/3} M(k)")
    ax_kin_r = Axis(fig[1, 2]; ratio_axis...,
                    ylabel = L"E(k)\,/\,E_{\mathrm{ref}}(k)", xticklabelsvisible = false)
    ax_mag_r = Axis(fig[2, 2]; ratio_axis...,
                    xlabel = L"kL/2\pi", ylabel = L"M(k)\,/\,M_{\mathrm{ref}}(k)")

    # Spectrum overlays (smoothed), one curve per run
    for i in 1:n
        _, _, kn_s, cE_s = kin_specs[i]
        lines!(ax_kin, kn_s, cE_s; color = colors[i], linewidth = curve_width)
        _, _, kn_s_m, cM_s = mag_specs[i]
        lines!(ax_mag, kn_s_m, cM_s; color = colors[i], linewidth = curve_width)
    end

    # Ratio panels: each non-reference run / run[ref_idx], on a common k-grid
    # built from the raw shell spectra. The reference itself is the y=1 line.
    hlines!(ax_kin_r, [1.0]; color = (:gray, 0.7), linestyle = :dash, linewidth = 1.5)
    hlines!(ax_mag_r, [1.0]; color = (:gray, 0.7), linestyle = :dash, linewidth = 1.5)
    kn_ref_k, cE_ref_k = kin_specs[ref_idx][1], kin_specs[ref_idx][2]
    kn_ref_m, cM_ref_m = mag_specs[ref_idx][1], mag_specs[ref_idx][2]
    for i in 1:n
        i == ref_idx && continue
        knk, ratk = ratio_on_common_grid(kn_ref_k, cE_ref_k, kin_specs[i][1], kin_specs[i][2])
        lines!(ax_kin_r, knk, ratk; color = colors[i], linewidth = curve_width)
        knm, ratm = ratio_on_common_grid(kn_ref_m, cM_ref_m, mag_specs[i][1], mag_specs[i][2])
        lines!(ax_mag_r, knm, ratm; color = colors[i], linewidth = curve_width)
    end

    # Legend (manual, drawn in series.order) in a dedicated column to the RIGHT
    # of the panels (col 3), so it never overlaps data however many runs there are.
    leg_elems  = [LineElement(color = colors[i], linewidth = curve_width) for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[1:2, 3], leg_elems, leg_labels;
           tellheight = false,
           framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 2), labelfont = fontname)
    Label(fig[1, 2, Top()], "ratio reference: run$(ref_idx)";
          fontsize = label_fontsize - 3, font = fontname, color = :gray30,
          halign = :right, padding = (0, 4, 2, 0))

    # Axis limits / linking
    linkxaxes!(ax_kin, ax_mag, ax_kin_r, ax_mag_r)
    for ax in (ax_kin, ax_mag, ax_kin_r, ax_mag_r)
        xlims!(ax, kn_min, kn_max)
    end

    colgap!(fig.layout, 12)
    rowgap!(fig.layout, 5)

    return fig
end

# Page 3 — temperature-binned distribution comparison (last snapshot)

"""
    binned_distribution(params, data, method, cool_table)
        → (; T, pdf, rho, press, pmag, beta, vA,
             ohm_T, ohm, visc_T, visc, ohm_frac_T, ohm_frac, visc_frac_T, visc_frac)

Temperature-binned diagnostics for a single snapshot, each normalised by that
run's own initial state (`T₀`, `ρ₀`, `p₀`) so two runs are directly comparable. Returns
the smoothed `T/T₀` grid `T` together with the temperature PDF `df/dlog₁₀(T/T₀)` (`pdf`), the
conditional mean density `⟨ρ⟩/ρ₀` (`rho`), the conditional mean thermal pressure `⟨P_th⟩/p₀`
(`press`), the conditional mean magnetic pressure `⟨P_mag⟩/p₀` (`pmag`), the conditional mean
plasma β `⟨β⟩` (`beta`, `:mean_of_ratios`), and the conditional RMS Alfvén speed `v_A/c_{s,0}`
(`vA`) — all on the shared `T` grid (page 3).

For page 4 it also returns the two heating channels `⟨ηJ²⟩` (`ohm`) and `⟨Φ_visc⟩` (`visc`)
in cgs (erg cm⁻³ s⁻¹), read from the in-situ fields, and the two dimensionless
heating-to-cooling ratios `⟨ηJ²/(nₑn_HΛ)⟩` (`ohm_frac`) and `⟨Φ_visc/(nₑn_HΛ)⟩` (`visc_frac`) via
[`avg_heat_cool_frac`](@ref) (`:mean_of_ratios`; denominator = the Townsend `nₑn_H Λ` rate from
`cool_table`). Each of these four curves carries its **own** smoothed abscissa (`ohm_T`,
`visc_T`, `ohm_frac_T`, `visc_frac_T`), because a channel can vanish in bins where the PDF is
finite — so its positive-sample T-range may be narrower than the PDF's. This mirrors
`diagnosis.jl`, which pairs every smoothed curve with its own abscissa.

Weighting is `method` (`:volume` or `:mass`); binning mirrors `diagnosis.jl::plot_distribution`.
"""
function binned_distribution(params::SimulationParameters, data::Dict, method::Symbol,
                             cool_table::Dict)
    T0    = params.T0
    p0    = params.pgas0
    T_min = 1e-3 * T0
    T_max = 1e2  * T0

    bin_centres, df_dlogT = temp_pdf(params, data, T_min, T_max; method = method)
    T_ratio               = bin_centres ./ T0
    T_s, pdf_s            = smooth_spectrum(T_ratio, df_dlogT; n_pts = 256)

    _, mean_rho, _, _  = avg_rho(params, data, T_min, T_max; method = method)
    _, rho_s           = smooth_spectrum(T_ratio, mean_rho ./ params.rho0; n_pts = 256)

    _, mean_press, _, _ = avg_pressure(params, data, T_min, T_max; method = method)
    _, press_s          = smooth_spectrum(T_ratio, mean_press ./ p0; n_pts = 256)

    _, mean_pmag, _, _ = avg_mag_pressure(params, data, T_min, T_max; method = method)
    _, pmag_s          = smooth_spectrum(T_ratio, mean_pmag ./ p0; n_pts = 256)

    # Plasma β (dimensionless, :mean_of_ratios) and RMS Alfvén speed v_A/c_{s,0}.
    _, mean_beta, _, _ = avg_beta(params, data, T_min, T_max; method = method, mode = :mean_of_ratios)
    _, beta_s          = smooth_spectrum(T_ratio, mean_beta; n_pts = 256)

    _, mean_vA, _, _ = avg_valfven(params, data, T_min, T_max; method = method)
    _, vA_s          = smooth_spectrum(T_ratio, mean_vA ./ params.cs0; n_pts = 256)

    # In-situ heating channels (already cgs, erg cm⁻³ s⁻¹, from avg_ohm / avg_visc_heat).
    # Each curve keeps its own smoothed abscissa (positive-sample range may differ from the PDF).
    bc_o, mean_ohm, _, _  = avg_ohm(params, data, T_min, T_max; method = method)
    ohm_T_s, ohm_s        = smooth_spectrum(bc_o ./ T0, mean_ohm; n_pts = 256)

    bc_v, mean_visc, _, _ = avg_visc_heat(params, data, T_min, T_max; method = method)
    visc_T_s, visc_s      = smooth_spectrum(bc_v ./ T0, mean_visc; n_pts = 256)

    # Heating-to-cooling ratios η J²/(nₑn_H Λ) and Φ_visc/(nₑn_H Λ) (dimensionless,
    # :mean_of_ratios). Denominator is the Townsend cooling rate (avg_heat_cool_frac).
    bc_of, ratio_ohm,  _, _ = avg_heat_cool_frac(params, data, T_min, T_max, cool_table;
                                                 method = method, channel = :ohmic)
    ohm_frac_T_s, ohm_frac_s = smooth_spectrum(bc_of ./ T0, ratio_ohm; n_pts = 256)

    bc_vf, ratio_visc, _, _ = avg_heat_cool_frac(params, data, T_min, T_max, cool_table;
                                                 method = method, channel = :viscous)
    visc_frac_T_s, visc_frac_s = smooth_spectrum(bc_vf ./ T0, ratio_visc; n_pts = 256)

    return (T = T_s, pdf = pdf_s, rho = rho_s, press = press_s, pmag = pmag_s,
            beta = beta_s, vA = vA_s,
            ohm_T = ohm_T_s, ohm = ohm_s, visc_T = visc_T_s, visc = visc_s,
            ohm_frac_T = ohm_frac_T_s, ohm_frac = ohm_frac_s,
            visc_frac_T = visc_frac_T_s, visc_frac = visc_frac_s)
end

"""
    _dist_axis_style(fontname, label_fontsize) → (; log_ticks, axis_style, int_exp_tickformat)

Shared log-log axis decorations for the page-3 / page-4 temperature-binned panels.
Returns the integer-power-of-10 tick list, the `axis_style` NamedTuple spliced into
each `Axis`, and the tick formatter (kept so callers can reuse it for overridden ticks).
"""
function _dist_axis_style(fontname, label_fontsize)
    # Render only clean integer powers of 10 as 10ⁿ; leave anything else blank
    # (Makie may fall back to evenly-spaced log-ticks when the data span < 1
    # decade, which would otherwise duplicate the "10⁰" label).
    function int_exp_tickformat(values)
        out = String[]
        for v in values
            if v <= 0
                push!(out, ""); continue
            end
            lv = log10(v); n = round(Int, lv)
            push!(out, isapprox(lv, n; atol = 1e-3) ? "10" * superscript(n) : "")
        end
        return out
    end
    log_ticks = Float64[10.0^i for i in -10:10]

    axis_style = (
        xscale = log10, yscale = log10,
        xgridvisible = false, ygridvisible = false,
        xticksmirrored = true, yticksmirrored = true,
        xticks = log_ticks, yticks = log_ticks,
        xticksize = -8, yticksize = -8,
        xminorticks = IntervalsBetween(9), yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorticksize = -6, yminorticksize = -6,
        xtickwidth = 1.5, ytickwidth = 1.5,
        xminortickwidth = 1.0, yminortickwidth = 1.0,
        spinewidth = 2.0,
        xtickformat = int_exp_tickformat, ytickformat = int_exp_tickformat,
        xlabelsize = label_fontsize, ylabelsize = label_fontsize,
        xlabelfont = fontname, ylabelfont = fontname,
        xticklabelfont = fontname, yticklabelfont = fontname,
    )
    return (; log_ticks, axis_style, int_exp_tickformat)
end

"""
    plot_distribution_comparison(bv, bm, series; ) → Figure

Build the 6-row × 2-col temperature-binned comparison figure (page 3) for the *last*
snapshot of each run, from the pre-computed [`binned_distribution`](@ref) tuples:
`bv[i]` / `bm[i]` are run `i`'s volume- / mass-weighted profiles (listed order).
Columns are Volume-Weighted | Mass-Weighted (matching `diagnosis.jl` page 1); rows are
the temperature PDF, the conditional mean density `⟨ρ⟩/ρ₀`, the conditional mean
thermal pressure `⟨P_th⟩/p₀`, the conditional mean magnetic pressure `⟨P_mag⟩/p₀`, the
conditional mean plasma β `⟨β⟩`, and the conditional RMS Alfvén speed `v_A/c_{s,0}`.
All runs are overlaid in every panel with the `series` colours (see [`run_series`](@ref)),
each normalised by its own run's initial state. The density row carries a dashed
isobaric reference `⟨ρ⟩/ρ₀ = (T/T₀)⁻¹` and the β row a dashed `β = 1` line. The heating
channels and their cooling ratios live on page 4 ([`plot_heating_comparison`](@ref)).
"""
function plot_distribution_comparison(bv::Vector, bm::Vector, series)

    n      = length(bv)
    colors = series.colors

    fontname       = FONT_SERIF   # bundled STIX Two Text (cluster-safe); see field_deriver.jl
    label_fontsize = 16
    title_fontsize = 18
    curve_width    = 3.0

    _, axis_style, _ = _dist_axis_style(fontname, label_fontsize)

    # Height: per-row ≈200 px; 6 rows (PDF, density, P_th, P_mag, β, v_A) → 1200.
    fig = Figure(size = (1340, 1200), figure_padding = (10, 15, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # Column titles
    Label(fig[1, 1], "Volume-Weighted"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)
    Label(fig[1, 2], "Mass-Weighted"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)

    # Axes: column 1 (volume), column 2 (mass). v_A is the bottom row → x-labelled.
    ax_pdf_v   = Axis(fig[2, 1]; axis_style..., ylabel = L"df_V / d\log_{10}(T/T_0)", xticklabelsvisible = false)
    ax_rho_v   = Axis(fig[3, 1]; axis_style..., ylabel = L"\langle \rho \rangle_V / \rho_0", xticklabelsvisible = false)
    ax_press_v = Axis(fig[4, 1]; axis_style..., ylabel = L"\langle P_{\mathrm{th}} \rangle_V / p_0", xticklabelsvisible = false)
    ax_pmag_v  = Axis(fig[5, 1]; axis_style..., ylabel = L"\langle P_{\mathrm{mag}} \rangle_V / p_0", xticklabelsvisible = false)
    ax_beta_v  = Axis(fig[6, 1]; axis_style..., ylabel = L"\langle \beta \rangle_V", xticklabelsvisible = false)
    ax_vA_v    = Axis(fig[7, 1]; axis_style..., xlabel = L"T / T_0", ylabel = L"v_{A,V} \,/\, c_{s,0}")

    ax_pdf_m   = Axis(fig[2, 2]; axis_style..., ylabel = L"df_M / d\log_{10}(T/T_0)", xticklabelsvisible = false)
    ax_rho_m   = Axis(fig[3, 2]; axis_style..., ylabel = L"\langle \rho \rangle_M / \rho_0", xticklabelsvisible = false)
    ax_press_m = Axis(fig[4, 2]; axis_style..., ylabel = L"\langle P_{\mathrm{th}} \rangle_M / p_0", xticklabelsvisible = false)
    ax_pmag_m  = Axis(fig[5, 2]; axis_style..., ylabel = L"\langle P_{\mathrm{mag}} \rangle_M / p_0", xticklabelsvisible = false)
    ax_beta_m  = Axis(fig[6, 2]; axis_style..., ylabel = L"\langle \beta \rangle_M", xticklabelsvisible = false)
    ax_vA_m    = Axis(fig[7, 2]; axis_style..., xlabel = L"T / T_0", ylabel = L"v_{A,M} \,/\, c_{s,0}")

    # Overlays: one curve per run, coloured by the series colormap
    for i in 1:n
        lines!(ax_pdf_v,   bv[i].T, bv[i].pdf;   color = colors[i], linewidth = curve_width)
        lines!(ax_rho_v,   bv[i].T, bv[i].rho;   color = colors[i], linewidth = curve_width)
        lines!(ax_press_v, bv[i].T, bv[i].press; color = colors[i], linewidth = curve_width)
        lines!(ax_pmag_v,  bv[i].T, bv[i].pmag;  color = colors[i], linewidth = curve_width)
        lines!(ax_beta_v,  bv[i].T, bv[i].beta;  color = colors[i], linewidth = curve_width)
        lines!(ax_vA_v,    bv[i].T, bv[i].vA;    color = colors[i], linewidth = curve_width)
        lines!(ax_pdf_m,   bm[i].T, bm[i].pdf;   color = colors[i], linewidth = curve_width)
        lines!(ax_rho_m,   bm[i].T, bm[i].rho;   color = colors[i], linewidth = curve_width)
        lines!(ax_press_m, bm[i].T, bm[i].press; color = colors[i], linewidth = curve_width)
        lines!(ax_pmag_m,  bm[i].T, bm[i].pmag;  color = colors[i], linewidth = curve_width)
        lines!(ax_beta_m,  bm[i].T, bm[i].beta;  color = colors[i], linewidth = curve_width)
        lines!(ax_vA_m,    bm[i].T, bm[i].vA;    color = colors[i], linewidth = curve_width)
    end

    # Isobaric references
    # Thermal-pressure panels: flat P_th = p₀ line.
    hlines!(ax_press_v, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
    hlines!(ax_press_m, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
    # Density panels: isobaric locus ⟨ρ⟩/ρ₀ = (T/T₀)⁻¹ (slope −1 in log-log) over the x-range.
    isobar_T = [1e-3, 1e2]
    lines!(ax_rho_v, isobar_T, 1.0 ./ isobar_T; color = :gray40, linewidth = 1.5, linestyle = :dash)
    lines!(ax_rho_m, isobar_T, 1.0 ./ isobar_T; color = :gray40, linewidth = 1.5, linestyle = :dash)
    # β = 1 reference (magnetic ≈ thermal pressure) on the plasma-β panels.
    hlines!(ax_beta_v, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
    hlines!(ax_beta_m, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)

    # Axis linking + limits
    all_axes = (ax_pdf_v, ax_rho_v, ax_press_v, ax_pmag_v, ax_beta_v, ax_vA_v,
                ax_pdf_m, ax_rho_m, ax_press_m, ax_pmag_m, ax_beta_m, ax_vA_m)
    linkxaxes!(all_axes...)
    for ax in all_axes
        xlims!(ax, 1e-3, 1e2)        # temperature range T/T₀ ∈ [1e-3, 1e2]
    end

    # Link y-axes within each row so the V/M panels are directly comparable.
    linkyaxes!(ax_pdf_v,   ax_pdf_m)
    linkyaxes!(ax_rho_v,   ax_rho_m)
    linkyaxes!(ax_press_v, ax_press_m)
    linkyaxes!(ax_pmag_v,  ax_pmag_m)
    linkyaxes!(ax_beta_v,  ax_beta_m)
    linkyaxes!(ax_vA_v,    ax_vA_m)

    # Explicit y-limits on BOTH linked axes (linkyaxes! shares autolimits only).
    ylims!(ax_pdf_v,   1e-3, 5e1);  ylims!(ax_pdf_m,   1e-3, 5e1)
    # Density ⟨ρ⟩/ρ₀ tracks the isobaric (T/T₀)⁻¹ line: ~1e-2 (hot, dilute) to ~1e3 (cold, dense).
    ylims!(ax_rho_v,   1e-2, 2e3);  ylims!(ax_rho_m,   1e-2, 2e3)
    # P_th: lower the upper limit so its top tick drops off the panel-boundary
    # (was 1e1, crowding the PDF row's bottom label); the curve peaks near 1.
    ylims!(ax_press_v, 1e-1, 3e0);  ylims!(ax_press_m, 1e-1, 3e0)
    # P_mag: raise the upper limit so the full curve shows and its top tick sits
    # clear of the P_th/P_mag boundary (use a non-power-of-10 to avoid a tick
    # landing exactly on the shared spine).
    ylims!(ax_pmag_v,  1e-2, 5e0);  ylims!(ax_pmag_m,  1e-2, 5e0)
    # β spans the cold (amplified, β~1) to hot (β~10²) phases; v_A/c_{s,0} matches diagnosis.jl.
    ylims!(ax_beta_v,  2e-2, 2e3);  ylims!(ax_beta_m,  2e-2, 2e3)
    ylims!(ax_vA_v,    1e-1, 1.2e1);  ylims!(ax_vA_m,    1e-1, 1.2e1)

    # Run legend (manual, drawn in series.order) in a column to the RIGHT of
    # the panels (col 3), spanning the plot rows; never overlaps data.
    leg_elems  = [LineElement(color = colors[i], linewidth = curve_width) for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[2:7, 3], leg_elems, leg_labels;
           tellheight = false,
           framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 2), labelfont = fontname)

    colgap!(fig.layout, 5)
    rowgap!(fig.layout, 5)

    return fig
end

"""
    plot_heating_comparison(bv, bm, series; ) → Figure

Build the 4-row × 2-col heating figure (page 4) for the *last* snapshot of each run,
from the pre-computed [`binned_distribution`](@ref) tuples (`bv[i]`/`bm[i]` =
run `i`'s volume/mass profiles). Columns are Volume-Weighted | Mass-Weighted; the
rows pair each resolved heating channel with its heating-to-cooling ratio (after
`diagnosis.jl` page-2 rows 5–6):

1. Ohmic heating `⟨ηJ²⟩` (cgs, erg cm⁻³ s⁻¹)
2. Ohmic-to-cooling ratio `⟨ηJ²/(nₑn_HΛ)⟩` (dimensionless; dashed line at 1 = local balance)
3. Viscous heating `⟨Φ_visc⟩` (cgs, erg cm⁻³ s⁻¹)
4. Viscous-to-cooling ratio `⟨Φ_visc/(nₑn_HΛ)⟩` (dimensionless; dashed line at 1)

All runs are overlaid in every panel with the `series` colours (see [`run_series`](@ref));
each run's cooling denominator is its own Townsend `nₑn_H Λ` rate.
"""
function plot_heating_comparison(bv::Vector, bm::Vector, series)

    n      = length(bv)
    colors = series.colors

    fontname       = FONT_SERIF
    label_fontsize = 16
    title_fontsize = 18
    curve_width    = 3.0

    _, axis_style, _ = _dist_axis_style(fontname, label_fontsize)

    # Heating-rate panels sit at cgs magnitudes (~10⁻²³), far below the dimensionless
    # ratio rows, so they get their own decade ticks.
    heat_yticks = Float64[10.0^i for i in -30:-14]

    # Height: per-row ≈200 px; 4 rows (Ohmic, Ohmic/cool, viscous, viscous/cool) → 800.
    fig = Figure(size = (1340, 800), figure_padding = (10, 15, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # Column titles
    Label(fig[1, 1], "Volume-Weighted"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)
    Label(fig[1, 2], "Mass-Weighted"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)

    # Axes: heating channel rows use cgs ticks; ratio rows are dimensionless.
    # The bottom row (viscous ratio) carries the x-label.
    ax_ohm_v  = Axis(fig[2, 1]; axis_style..., yticks = heat_yticks, xticklabelsvisible = false,
                     ylabel = L"\langle \eta J^2 \rangle_V\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]")
    ax_ofr_v  = Axis(fig[3, 1]; axis_style..., xticklabelsvisible = false,
                     ylabel = L"\langle \eta J^2 / (n_e n_H \Lambda) \rangle_V")
    ax_vis_v  = Axis(fig[4, 1]; axis_style..., yticks = heat_yticks, xticklabelsvisible = false,
                     ylabel = L"\langle \Phi_{\mathrm{visc}} \rangle_V\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]")
    ax_vfr_v  = Axis(fig[5, 1]; axis_style..., xlabel = L"T / T_0",
                     ylabel = L"\langle \Phi_{\mathrm{visc}} / (n_e n_H \Lambda) \rangle_V")

    ax_ohm_m  = Axis(fig[2, 2]; axis_style..., yticks = heat_yticks, xticklabelsvisible = false,
                     ylabel = L"\langle \eta J^2 \rangle_M\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]")
    ax_ofr_m  = Axis(fig[3, 2]; axis_style..., xticklabelsvisible = false,
                     ylabel = L"\langle \eta J^2 / (n_e n_H \Lambda) \rangle_M")
    ax_vis_m  = Axis(fig[4, 2]; axis_style..., yticks = heat_yticks, xticklabelsvisible = false,
                     ylabel = L"\langle \Phi_{\mathrm{visc}} \rangle_M\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]")
    ax_vfr_m  = Axis(fig[5, 2]; axis_style..., xlabel = L"T / T_0",
                     ylabel = L"\langle \Phi_{\mathrm{visc}} / (n_e n_H \Lambda) \rangle_M")

    # Overlays: one curve per run, coloured by the series colormap. Each curve
    # uses its own smoothed abscissa (see binned_distribution).
    for i in 1:n
        c = colors[i]
        lines!(ax_ohm_v, bv[i].ohm_T,       bv[i].ohm;       color = c, linewidth = curve_width)
        lines!(ax_ohm_m, bm[i].ohm_T,       bm[i].ohm;       color = c, linewidth = curve_width)
        lines!(ax_ofr_v, bv[i].ohm_frac_T,  bv[i].ohm_frac;  color = c, linewidth = curve_width)
        lines!(ax_ofr_m, bm[i].ohm_frac_T,  bm[i].ohm_frac;  color = c, linewidth = curve_width)
        lines!(ax_vis_v, bv[i].visc_T,      bv[i].visc;      color = c, linewidth = curve_width)
        lines!(ax_vis_m, bm[i].visc_T,      bm[i].visc;      color = c, linewidth = curve_width)
        lines!(ax_vfr_v, bv[i].visc_frac_T, bv[i].visc_frac; color = c, linewidth = curve_width)
        lines!(ax_vfr_m, bm[i].visc_frac_T, bm[i].visc_frac; color = c, linewidth = curve_width)
    end

    # Local thermal-balance reference: heating = radiative cooling (ratio = 1).
    for ax in (ax_ofr_v, ax_ofr_m, ax_vfr_v, ax_vfr_m)
        hlines!(ax, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
    end

    # Axis linking + limits
    all_axes = (ax_ohm_v, ax_ofr_v, ax_vis_v, ax_vfr_v,
                ax_ohm_m, ax_ofr_m, ax_vis_m, ax_vfr_m)
    linkxaxes!(all_axes...)
    for ax in all_axes
        xlims!(ax, 1e-3, 1e2)        # temperature range T/T₀ ∈ [1e-3, 1e2]
    end

    # Link y-axes within each row so the V/M panels are directly comparable.
    linkyaxes!(ax_ohm_v, ax_ohm_m)
    linkyaxes!(ax_ofr_v, ax_ofr_m)
    linkyaxes!(ax_vis_v, ax_vis_m)
    linkyaxes!(ax_vfr_v, ax_vfr_m)

    # Explicit y-limits on BOTH linked axes (linkyaxes! shares autolimits only).
    # Heating rates are cgs (erg cm⁻³ s⁻¹); fixed decade window bracketing ~10⁻²³.
    ylims!(ax_ohm_v, 1e-28, 1e-21);  ylims!(ax_ohm_m, 1e-28, 1e-21)
    ylims!(ax_vis_v, 1e-28, 1e-21);  ylims!(ax_vis_m, 1e-28, 1e-21)
    # Heating-to-cooling ratios are dimensionless; bracket the balance line (ratio = 1).
    ylims!(ax_ofr_v, 1e-3, 3e0);  ylims!(ax_ofr_m, 1e-3, 3e0)
    ylims!(ax_vfr_v, 1e-3, 3e0);  ylims!(ax_vfr_m, 1e-3, 3e0)

    # Run legend (manual, drawn in series.order) in a column to the RIGHT of
    # the panels (col 3), spanning the plot rows; never overlaps data.
    leg_elems  = [LineElement(color = colors[i], linewidth = curve_width) for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[2:5, 3], leg_elems, leg_labels;
           tellheight = false,
           framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 2), labelfont = fontname)

    colgap!(fig.layout, 5)
    rowgap!(fig.layout, 5)

    return fig
end

# History columns provide normalized, volume-integrated dissipation for the
# whole box and Halpha window. Time averaging uses the fresh/restart rule;
# channel totals are summed sample by sample before scatter is measured.

"""
    elapsed_teddy(params, time_code) → Vector{Float64}

Elapsed time of a history record in units of that run's own eddy turnover time,
`(t - t₀)/t_eddy`, where `t₀` is the record's FIRST sample.

The zero point matters here in a way it does not for absolute-time plots: a run continued from
a checkpoint writes a `.hst` that begins at whatever code time the restart resumed from (the
256³ record on disk starts near `t/t_eddy ≈ 4.7`), so plotting runs against raw `t/t_eddy`
staggers their curves by an artefact of job scheduling. Zeroing each run on its own first
sample puts every curve at the same origin and makes the x-axis elapsed *simulated* time.

Shared by [`dissipation_ratio_stats`](@ref) and [`plot_dissipation_history`](@ref) so the
averaging window and the curve it is drawn over are always on the same clock.
"""
elapsed_teddy(params::SimulationParameters, time_code::AbstractVector) =
    (Float64.(time_code) .- minimum(time_code)) ./ eddy_turnover_time(params)

"""
    starts_fresh(params, time_code) → Bool

Whether a history record begins at t = 0 — i.e. holds the run's OWN spin-up from the seed
field — rather than being a restart-continued record that begins at the checkpoint time it
resumed from. Decided on the earliest sample in ABSOLUTE code time, which must lie within
[`DISS_FRESH_T0_TOL_TEDDY`](@ref) eddy turnover times of zero.

A run requeued into the SAME directory appends to its original `.hst` (several header lines,
one per segment), so it still starts at 0 and is — correctly — fresh: its spin-up is on the
record. Only a run seeded from another run's checkpoint into a new directory reads as a restart.
Selects the averaging rule of [`dissipation_ratio_stats`](@ref) (see
[`DISS_AVG_SPINUP_TEDDY`](@ref)).
"""
starts_fresh(params::SimulationParameters, time_code::AbstractVector) =
    !isempty(time_code) &&
    minimum(time_code) <= DISS_FRESH_T0_TOL_TEDDY * eddy_turnover_time(params)

"""
    dissipation_ratio_stats(params, hst; spinup_teddy, last_frac) → (; window, n, rule, ohm_tot, …, all_win)

Time-average the six explicit-dissipation fractions of one run over its saturated window, which
ends at the run's LAST `.hst` sample and starts according to whether the record holds the run's
own spin-up ([`starts_fresh`](@ref); the reasoning is at [`DISS_AVG_SPINUP_TEDDY`](@ref)):

- `rule = :spinup` — FRESH record (begins at t = 0): `(t - t₀)/t_eddy ≥ spinup_teddy`.
- `rule = :last_frac` — RESTART-continued record: its last `last_frac`.
- `rule = :too_short` — fresh record that does not get past `spinup_teddy`: there is no
  saturated window, so `n = 0` and every channel is NaN (no page-6 point, no page-5 band), while
  `window = (spinup_teddy, t_end)` keeps how far the record got for `main`'s warning.
- `rule = :none` — no usable dissipation history (`n = 0`).

Each of `ohm_tot`, `ohm_win`, `visc_tot`, `visc_win`, `all_tot`, `all_win` is a
`(mean, sd)` pair — `sd` is ONE sample standard deviation over the window, i.e. the temporal
fluctuation of the saturated state; pages 5–7 widen it to [`DISS_ERR_NSIGMA`](@ref)`·sd` for
display. `n` is the number of samples averaged and `window` is `(t_start, t_end)` in units of
`(t - t₀)/t_eddy`, i.e. measured from that run's OWN first history sample — the same shifted
clock page 5 plots on, so a restart-continued record that begins at code time 10 still reads
from 0. Runs are therefore compared by elapsed time, not by absolute code time.

Everything is NaN (`n = 0`, `rule = :none`) when the run has no history or predates the pgen
that writes these columns, so a mixed set of runs degrades to "that run has no point" rather
than erroring.
"""
function dissipation_ratio_stats(params::SimulationParameters, hst;
                                 spinup_teddy::Real = DISS_AVG_SPINUP_TEDDY,
                                 last_frac::Real    = DISS_AVG_LAST_FRAC)
    nan_pair = (mean = NaN, sd = NaN)
    no_data  = (window = (NaN, NaN), n = 0, rule = :none,
                ohm_tot = nan_pair, ohm_win  = nan_pair,
                visc_tot = nan_pair, visc_win = nan_pair,
                all_tot = nan_pair, all_win  = nan_pair)

    r = hst_dissipation_ratios(hst)
    r === nothing && return no_data
    isempty(r.time) && return no_data

    # Each run on its OWN eddy turnover time, and zeroed on its OWN first sample: a run
    # continued from a checkpoint has a .hst that starts at whatever code time the restart
    # resumed from, which is an artefact of the job's history, not of the physics.
    t = elapsed_teddy(params, r.time)
    t_first, t_last = minimum(t), maximum(t)   # t_first == 0 by construction

    # Where the window starts depends on whether the spin-up is on the record at all (see
    # DISS_AVG_SPINUP_TEDDY): a fresh record is cut at a FIXED elapsed time, a restart-continued
    # one a fixed FRACTION back from its end. A fresh record that never gets past the cut has no
    # saturated window at all — it is reported, not averaged.
    fresh      = starts_fresh(params, r.time)
    spin_start = t_first + Float64(spinup_teddy)
    (fresh && !(t_last > spin_start)) &&
        return merge(no_data, (window = (spin_start, t_last), rule = :too_short))

    f       = clamp(Float64(last_frac), 0.0, 1.0)
    rule    = fresh ? :spinup : :last_frac
    t_start = fresh ? spin_start : t_last - f * (t_last - t_first)
    sel     = t .>= t_start
    any(sel) || (sel = t .>= t_last)          # degenerate span ⇒ keep the final sample(s)
    any(sel) || return no_data                # non-finite time column ⇒ nothing to average

    # NaNs (absent channel, or a padded ragged row) are dropped per channel rather than
    # poisoning the whole run: a run may legitimately have Ohmic but not viscous data.
    function stat(v)
        x = [y for y in v[sel] if isfinite(y)]
        isempty(x) && return nan_pair
        return (mean = mean(x), sd = length(x) > 1 ? std(x) : 0.0)
    end

    return (window = (t_start, t_last), n = count(sel), rule = rule,
            ohm_tot  = stat(r.ohm_tot),  ohm_win  = stat(r.ohm_win),
            visc_tot = stat(r.visc_tot), visc_win = stat(r.visc_win),
            all_tot  = stat(r.all_tot),  all_win  = stat(r.all_win))
end

# The two window-rule numbers as they are PRINTED, so captions, table and console never retype them.
_diss_spinup_str() = @sprintf("%g", Float64(DISS_AVG_SPINUP_TEDDY))
_diss_last_pct()   = round(Int, 100 * clamp(Float64(DISS_AVG_LAST_FRAC), 0, 1))

"""
    diss_window_cell(st) → String

Short name of the averaging-window rule behind one run's [`dissipation_ratio_stats`](@ref)
tuple `st` — the page-7 "Window rule" cell and the console log (FONT_MONO has the `≥` glyph).
"""
function diss_window_cell(st)
    st.rule === :spinup    && return "fresh: ≥ $(_diss_spinup_str()) t_eddy"
    st.rule === :last_frac && return "restart: last $(_diss_last_pct()) %"
    st.rule === :too_short && return "fresh: too short"
    return "n/a"
end

"""
    diss_window_clause(stats_list) → String

The window clause of the page-5 and page-6 captions, e.g. "from (t-t₀)/t_eddy = 2 onward for
runs started at t = 0, over the last 67 % for restart-continued runs". Names only the rules that
actually produced a point in `stats_list`, so a scan of fresh runs does not advertise a restart
rule it never applied (and vice versa); runs WITHOUT a point are [`diss_too_short_note`](@ref)'s
business. Worded without `≥`, which FONT_SERIF (STIX Two Text) lacks — Makie would silently set
that one glyph in a sans-serif fallback face.
"""
function diss_window_clause(stats_list::AbstractVector)
    rules     = Set(st.rule for st in stats_list)
    spin, pct = _diss_spinup_str(), _diss_last_pct()
    parts     = String[]
    :spinup    in rules && push!(parts, "from (t-t₀)/t_eddy = $spin onward for runs started at t = 0")
    :last_frac in rules && push!(parts, "over the last $pct % for restart-continued runs")
    isempty(parts) && return "over each run's saturated window"
    return join(parts, ", ")
end

"""
    diss_too_short_note(stats_list) → String

Caption sentence, WITH its leading space, saying that fresh runs which never got past the spin-up
cut have no point — or `""` when `stats_list` holds none. Separate from
[`diss_window_clause`](@ref) because it reports an absence, not a window, and does not parse as
one inside "mean ± 3σ …".
"""
diss_too_short_note(stats_list::AbstractVector) =
    any(st -> st.rule === :too_short, stats_list) ?
        " No point for runs started at t = 0 that never get past $(_diss_spinup_str()) t_eddy." : ""

# Page 5 — dissipation-ratio history

"""
    plot_dissipation_history(params_list, hst_list, stats_list, series; …) → Figure

Build the 3-row × 2-col dissipation-ratio history figure (page 5): the full `.hst` time series
of every run overlaid versus ELAPSED time `(t - t₀)/t_eddy` (see [`elapsed_teddy`](@ref) — every
curve starts at the origin, so restart-continued records are not staggered by the code time
they happened to resume from), on a log y-axis shared with page 6. Rows are the Ohmic, viscous
and combined explicit dissipation as a fraction of the injected power; columns are the whole
box and the Hα-emitting window. The dashed line at 1 marks dissipation = injection.

Over each run's page-6 averaging window (`stats_list[i].window`) the panel also draws that
run's time-averaged value as a dashed segment inside a ±[`DISS_ERR_NSIGMA`](@ref)σ band, in the
run's own colour — so every point and error bar on page 6 can be traced back to the stretch of
curve it came from. Pass `show_window = false` for the bare curves.

The band, not any spectral analysis, is what sizes a run: σ here is the point-to-point scatter,
so it is an UPPER bound on the error of the time-average (correlated samples can only make the
error of the mean smaller). At σ/⟨·⟩ ≈ 2–5 % against η rungs that differ by tens of percent,
these records are already long enough — see the note in [`DISS_ERR_NSIGMA`](@ref).

Runs need not share a duration: the x-range runs from 0 to the longest record.
A run whose history is missing, or predates the pgen that writes these columns, contributes no
curve but keeps its legend entry.
"""
function plot_dissipation_history(params_list::Vector{<:SimulationParameters},
                                  hst_list::Vector, stats_list::Vector, series;
                                  show_window::Bool = true,
                                  ylims = HEAT_RATIO_YLIMS,
                                  T_lo_K::Real = HALPHA_T_WINDOW_K[1],
                                  T_hi_K::Real = HALPHA_T_WINDOW_K[2])
    n      = length(params_list)
    colors = series.colors

    fontname       = FONT_SERIF
    label_fontsize = 16
    title_fontsize = 18
    curve_width    = 2.0

    # Log y (magnitudes span decades across an η scan) but LINEAR x (time) — so neither
    # `_dist_axis_style` (log-log) nor plot_history_comparison's style (linear-linear) fits;
    # the decade ticks and formatter are reused from the former so page 5 and page 6 label
    # their shared y-range identically.
    log_ticks, _, int_exp_tickformat = _dist_axis_style(fontname, label_fontsize)
    axis_style = (
        yscale = log10,
        xgridvisible = false, ygridvisible = false,
        xticksmirrored = true, yticksmirrored = true,
        yticks = log_ticks, ytickformat = int_exp_tickformat,
        xticksize = -8, yticksize = -8,
        xminorticks = IntervalsBetween(5), yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorticksize = -6, yminorticksize = -6,
        xtickwidth = 1.5, ytickwidth = 1.5,
        xminortickwidth = 1.0, yminortickwidth = 1.0,
        spinewidth = 2.0,
        xlabelsize = label_fontsize, ylabelsize = label_fontsize,
        xlabelfont = fontname, ylabelfont = fontname,
        xticklabelfont = fontname, yticklabelfont = fontname,
    )

    # Height: per-row ≈250 px; 3 rows → 800, plus ~60 for the caption row under the x-labels.
    fig = Figure(size = (1340, 860), figure_padding = (10, 15, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # Column titles
    Label(fig[1, 1], "Total box"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)
    Label(fig[1, 2], "Hα window ($(round(Int, T_lo_K))–$(round(Int, T_hi_K)) K)";
          fontsize = title_fontsize, font = fontname, tellwidth = false, halign = :center)

    # Pre-pass: read every run's series and take the union of their time spans BEFORE the
    # axes exist, so the limits can be fixed at construction. That matters for more than
    # tidiness: when no run has these columns the panels hold only the x-infinite
    # `hlines!`, whose autolimits are empty in x, and any later `xlims!`/`ylims!`/`limits!`
    # pushes that degenerate rectangle through Makie's camera update, which asserts on it.
    curves = Any[nothing for _ in 1:n]
    t_lo, t_hi = Inf, -Inf
    for i in 1:n
        r = hst_dissipation_ratios(hst_list[i])
        (r === nothing || isempty(r.time)) && continue
        # Own t_eddy AND own zero point, exactly as dissipation_ratio_stats does it, so the
        # shaded window below lands on the right stretch of this curve.
        t = elapsed_teddy(params_list[i], r.time)
        t_lo = min(t_lo, minimum(t))                       # 0 whenever any run has data
        t_hi = max(t_hi, maximum(t))
        curves[i] = (t = t, r = r)
    end
    xlo, xhi = (isfinite(t_lo) && isfinite(t_hi) && t_hi > t_lo) ? (t_lo, t_hi) : (0.0, 1.0)
    lims = (xlo, xhi, first(ylims), last(ylims))   # y fixed & shared with page 6

    xlab = L"(t - t_0) / t_{\mathrm{eddy}}"
    ax_ohm_t = Axis(fig[2, 1]; axis_style..., limits = lims, xticklabelsvisible = false,
                    ylabel = L"\int \eta J^2 \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_ohm_w = Axis(fig[2, 2]; axis_style..., limits = lims, xticklabelsvisible = false)
    ax_vis_t = Axis(fig[3, 1]; axis_style..., limits = lims, xticklabelsvisible = false,
                    ylabel = L"\int \Phi_{\mathrm{visc}} \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_vis_w = Axis(fig[3, 2]; axis_style..., limits = lims, xticklabelsvisible = false)
    ax_all_t = Axis(fig[4, 1]; axis_style..., limits = lims, xlabel = xlab,
                    ylabel = L"\int (\eta J^2 + \Phi_{\mathrm{visc}}) \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_all_w = Axis(fig[4, 2]; axis_style..., limits = lims, xlabel = xlab)

    all_axes = (ax_ohm_t, ax_ohm_w, ax_vis_t, ax_vis_w, ax_all_t, ax_all_w)

    # Dissipation = injection reference, drawn first so the curves sit on top of it.
    for ax in all_axes
        hlines!(ax, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
    end

    # A log axis cannot render y ≤ 0 (the ratios start at exactly 0 before the field
    # amplifies, and an ideal channel is 0 throughout), so blank those samples out — the
    # curve simply begins where it first becomes positive instead of warning per point.
    positive(v) = [(isfinite(y) && y > 0) ? y : NaN for y in v]
    y_floor     = first(ylims) * 1.02   # keep clamped band edges off the bottom spine

    for i in 1:n
        curves[i] === nothing && continue
        t, r = curves[i].t, curves[i].r

        c = colors[i]
        for (ax, y) in ((ax_ohm_t, r.ohm_tot),  (ax_ohm_w, r.ohm_win),
                        (ax_vis_t, r.visc_tot), (ax_vis_w, r.visc_win),
                        (ax_all_t, r.all_tot),  (ax_all_w, r.all_win))
            lines!(ax, t, positive(y); color = c, linewidth = curve_width)
        end

        # The page-6 measurement, drawn over the stretch it was measured on
        show_window || continue
        st = stats_list[i]
        (st.n > 0 && all(isfinite, st.window)) || continue
        w0, w1 = st.window
        w1 > w0 || continue
        for (ax, y, p) in ((ax_ohm_t, r.ohm_tot,  st.ohm_tot),
                           (ax_ohm_w, r.ohm_win,  st.ohm_win),
                           (ax_vis_t, r.visc_tot, st.visc_tot),
                           (ax_vis_w, r.visc_win, st.visc_win),
                           (ax_all_t, r.all_tot,  st.all_tot),
                           (ax_all_w, r.all_win,  st.all_win))
            (isfinite(p.mean) && p.mean > 0) || continue
            # Start the band at the first sample this CHANNEL actually contributed, not at the
            # nominal window edge: on a ragged .hst (restart across the pgen change) the early
            # rows are NaN and were dropped from the average, so a band drawn to w0 would
            # bracket a stretch of curve that is not there.
            live = [t[k] for k in eachindex(y, t) if t[k] >= w0 && isfinite(y[k])]
            isempty(live) && continue
            b0 = max(w0, minimum(live))
            w1 > b0 || continue
            sd = DISS_ERR_NSIGMA * (isfinite(p.sd) ? p.sd : 0.0)
            lo = max(p.mean - sd, y_floor)   # ±Nσ can reach ≤ 0; clamp onto the log panel
            hi = p.mean + sd
            band!(ax, [b0, w1], [lo, lo], [hi, hi]; color = (c, 0.15))
            lines!(ax, [b0, w1], [p.mean, p.mean];
                   color = c, linewidth = 2.0, linestyle = :dash)
        end
    end

    # No linkxaxes!/xlims! here: every panel was constructed with explicit `limits`, which both
    # aligns the rows and keeps Makie away from the autolimits of an empty axis.

    leg_elems  = [LineElement(color = colors[i], linewidth = curve_width) for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[2:4, 3], leg_elems, leg_labels;
           tellheight = false, framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 2), labelfont = fontname)

    if show_window
        Label(fig[5, 1:2],
              "Dashed segment + shaded band: mean ± $(DISS_ERR_NSIGMA)σ " *
              "$(diss_window_clause(stats_list)) — " *
              "the data points and error bars of the dissipation-channel page." *
              diss_too_short_note(stats_list);
              fontsize = label_fontsize - 3, font = fontname,
              color = :gray25, tellwidth = false, halign = :center,
              word_wrap = true)   # the clause grows with the number of window rules in play
    end

    colgap!(fig.layout, 5)
    rowgap!(fig.layout, 5)

    return fig
end

# Page 6 — dissipation channels vs η / resolution

"""
    plot_heating_scaling(params_list, diss_stats, series, mode; T_lo_K, T_hi_K) → Figure

Build the 3-row × 2-col dissipation-channel figure (page 6): one point per run, the x-axis
being η_ohm (log10) or the linear resolution N (log2), so it is only meaningful for
`mode ∈ (:eta, :resolution)`. Rows are the Ohmic, viscous and combined explicit dissipation as
a fraction of the injected power `Ėinj = dedt`; columns are the whole box and the Hα window.
The dashed line at 1 marks dissipation = injection.

Each point is the TIME AVERAGE of the corresponding `.hst` column over that run's saturated
window and its error bar the ±[`DISS_ERR_NSIGMA`](@ref)σ temporal fluctuation there —
`diss_stats[i]` is run i's [`dissipation_ratio_stats`](@ref) tuple, and page 5 shows the curves
these came from. No hdf5 snapshot, volume integration or division by `dedt` happens on this
side: the pgen already normalises each column by Ėinj (see `hst_dissipation` in
resistive_TI.cpp). Points are deliberately left unlabelled — the table page that follows
carries the same numbers at higher precision without crowding the markers.

Ideal runs (η or ν floored from 0) are dropped from the corresponding channel's panels — and,
in `:eta` mode, from every panel (x = η is undefined for an ideal run).
"""
function plot_heating_scaling(params_list::Vector{<:SimulationParameters}, diss_stats::Vector,
                              series, mode::Symbol;
                              T_lo_K::Real = HALPHA_T_WINDOW_K[1],
                              T_hi_K::Real = HALPHA_T_WINDOW_K[2])
    mode in (:eta, :resolution) ||
        error("plot_heating_scaling: mode must be :eta or :resolution, got :$mode.")

    n      = length(params_list)
    colors = series.colors

    fontname       = FONT_SERIF
    label_fontsize = 16
    title_fontsize = 18
    marker_size    = 12

    _, axis_style, _ = _dist_axis_style(fontname, label_fontsize)

    # Height: per-row ≈250 px; 3 rows (Ohmic, viscous, combined) + a caption row → 860, matching
    # page 5 so the two pages' panels line up when the PDF is paged through.
    fig = Figure(size = (1340, 860), figure_padding = (10, 15, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # Per-run masks & x-values (NaN ⇒ that run is excluded from the panel)
    # Ideal runs have η/ν floored to IDEAL_DIFFUSIVITY (1e-10) but the pgen writes their
    # dissipation as exactly 0, so a naive y>0 filter is not enough — mask on
    # is_ideal_diffusivity.
    ideal_e  = [is_ideal_diffusivity(p.eta_ohm) for p in params_list]
    ideal_nu = [is_ideal_diffusivity(p.nu_iso)  for p in params_list]

    # In :eta mode the x-coordinate IS η, so an ideal (floored-η) run has no defined x and is
    # dropped everywhere; in :resolution mode x = N is always defined.
    xs = mode === :eta ?
        [ideal_e[i] ? NaN : params_list[i].eta_ohm for i in 1:n] :
        Float64[p.nx1 for p in params_list]

    # (mean, σ) per run, with the ideal-channel mask applied. The combined row keeps a run that
    # is ideal in only ONE channel: the pgen writes 0 for that channel, so `all_*` is already
    # its true total — masking it to NaN would silently delete a valid point.
    masked(mask, sel) = ([mask[i] ? NaN : sel(diss_stats[i]).mean for i in 1:n],
                         [mask[i] ? NaN : sel(diss_stats[i]).sd   for i in 1:n])
    both(sel)         = ([sel(diss_stats[i]).mean for i in 1:n],
                         [sel(diss_stats[i]).sd   for i in 1:n])

    y_ohm_tot, e_ohm_tot = masked(ideal_e,  s -> s.ohm_tot)
    y_ohm_win, e_ohm_win = masked(ideal_e,  s -> s.ohm_win)
    y_vis_tot, e_vis_tot = masked(ideal_nu, s -> s.visc_tot)
    y_vis_win, e_vis_win = masked(ideal_nu, s -> s.visc_win)
    y_all_tot, e_all_tot = both(s -> s.all_tot)
    y_all_win, e_all_win = both(s -> s.all_win)

    # Column titles
    Label(fig[1, 1], "Total box"; fontsize = title_fontsize, font = fontname,
          tellwidth = false, halign = :center)
    Label(fig[1, 2], "Hα window ($(round(Int, T_lo_K))–$(round(Int, T_hi_K)) K)";
          fontsize = title_fontsize, font = fontname, tellwidth = false, halign = :center)

    # Mode-dependent x-axis overrides (spliced AFTER axis_style so they win)
    # :resolution keeps xtickformat a FUNCTION (never a manual (values,labels) tuple, which would
    # MethodError against the splatted formatter) and hides the decade-shaped minor ticks.
    if mode === :eta
        x_over  = (;)                        # keep axis_style's log10 + powers-of-10 ticks
        x_label = L"\eta\;[\mathrm{code}]"
    else
        N_ticks = sort(unique(Float64[p.nx1 for p in params_list]))
        x_over  = (; xscale = log2,
                     xticks = N_ticks,
                     xtickformat = (vs -> [string(round(Int, v)) for v in vs]),
                     xminorticksvisible = false)
        x_label = L"N\;\mathrm{(cells\;per\;side)}"
    end

    # Fixed limits, resolved BEFORE the axes exist
    # x spans the runs' scan coordinate with a margin; y is FIXED (not autolimits) to the SAME
    # range page 5 plots the curves on, so a point here sits at the height of the dashed segment
    # there, and successive reports overlay exactly. Both go in at construction: if no run has
    # usable history the panels hold only the x-infinite `hlines!`, whose autolimits are empty
    # in x, and any later `xlims!`/`limits!` trips an assertion in Makie's camera update.
    finite_x = filter(x -> isfinite(x) && x > 0, xs)
    xlo, xhi = isempty(finite_x) ? (mode === :eta ? (1e-6, 1e-1) : (1e2, 2e3)) :
               mode === :eta ? (minimum(finite_x) / 2.5,  maximum(finite_x) * 2.5) :
                               (minimum(finite_x) / 1.35, maximum(finite_x) * 1.35)
    lims = (xlo, xhi, first(HEAT_RATIO_YLIMS), last(HEAT_RATIO_YLIMS))

    # Axes (grid rows 2–3 hide x tick labels; grid row 4 carries the x-label). Left column
    # labelled; the Total/Window distinction is carried by the column titles.
    ax_orf_t = Axis(fig[2, 1]; axis_style..., x_over..., limits = lims, xticklabelsvisible = false,
                    ylabel = L"\int \eta J^2 \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_orf_w = Axis(fig[2, 2]; axis_style..., x_over..., limits = lims, xticklabelsvisible = false)
    ax_vrf_t = Axis(fig[3, 1]; axis_style..., x_over..., limits = lims, xticklabelsvisible = false,
                    ylabel = L"\int \Phi_{\mathrm{visc}} \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_vrf_w = Axis(fig[3, 2]; axis_style..., x_over..., limits = lims, xticklabelsvisible = false)
    ax_arf_t = Axis(fig[4, 1]; axis_style..., x_over..., limits = lims, xlabel = x_label,
                    ylabel = L"\int (\eta J^2 + \Phi_{\mathrm{visc}}) \, dV \,/\, \dot{E}_{\mathrm{inj}}")
    ax_arf_w = Axis(fig[4, 2]; axis_style..., x_over..., limits = lims, xlabel = x_label)

    # Draw one panel: connector line + ±Nσ bars + coloured points, valid runs only,
    # sorted in x. Values are NOT annotated in-panel — at three runs or more the labels
    # crowd the markers, and the table page opposite carries them at full precision.
    y_floor = first(HEAT_RATIO_YLIMS) * 1.02   # a log panel cannot draw a whisker down to ≤ 0

    function draw_panel!(ax, ys, es; ref1 = true)
        ref1 && hlines!(ax, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)
        keep = [i for i in 1:n if isfinite(xs[i]) && isfinite(ys[i]) && xs[i] > 0 && ys[i] > 0]
        isempty(keep) && return
        perm = keep[sortperm(xs[keep])]

        sd   = [DISS_ERR_NSIGMA * (isfinite(es[i]) ? es[i] : 0.0) for i in perm]
        y    = ys[perm]
        hi_y = y .+ sd
        lo_y = max.(y .- sd, y_floor)          # clamp the lower whisker onto the panel

        lines!(ax, xs[perm], y; color = (:gray, 0.6), linewidth = 1.5)
        errorbars!(ax, xs[perm], y, y .- lo_y, hi_y .- y;
                   color = colors[perm], linewidth = 2.0, whiskerwidth = 10)
        scatter!(ax, xs[perm], y; color = colors[perm], markersize = marker_size)
    end

    draw_panel!(ax_orf_t, y_ohm_tot, e_ohm_tot)
    draw_panel!(ax_orf_w, y_ohm_win, e_ohm_win)
    draw_panel!(ax_vrf_t, y_vis_tot, e_vis_tot)
    draw_panel!(ax_vrf_w, y_vis_win, e_vis_win)
    draw_panel!(ax_arf_t, y_all_tot, e_all_tot)
    draw_panel!(ax_arf_w, y_all_win, e_all_win)

    # Run legend (markers, drawn in series.order) to the RIGHT of the panels (col 3).
    # All runs stay in the legend even when masked from panels (legend = run roster).
    leg_elems  = [MarkerElement(color = colors[i], marker = :circle, markersize = marker_size)
                  for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[2:4, 3], leg_elems, leg_labels;
           tellheight = false, framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 12), labelfont = fontname)

    Label(fig[5, 1:2],
          "Point = .hst time average $(diss_window_clause(diss_stats)); " *
          "bar = ±$(DISS_ERR_NSIGMA)σ temporal fluctuation there." *
          diss_too_short_note(diss_stats) *
          " Exact values on the following table page.";
          fontsize = label_fontsize - 3, font = fontname,
          color = :gray25, tellwidth = false, halign = :center,
          word_wrap = true)

    colgap!(fig.layout, 5)
    rowgap!(fig.layout, 5)

    return fig
end

# Page 7 — tabulated page-6 measurements

"""
    plot_heating_table_page(params_list, diss_stats, series, mode) → Figure

Tabulate the data points of page 6 ([`plot_heating_scaling`](@ref)) so the exact numbers can be
read off — page 6 draws no in-panel labels, so this page is the only place they appear. Two
blocks — **Total box** and **Hα window** — each with three value rows: ∫ηJ²dV, ∫Φ_visc dV and
their sum, all divided by `Ėinj = dedt`, printed as `mean ± Nσ` with the SAME
[`DISS_ERR_NSIGMA`](@ref) multiplier the plotted error bars use. Four header rows carry the
window rule ([`diss_window_cell`](@ref): fresh vs restart-continued record), the averaging window
(in elapsed `(t - t₀)/t_eddy`), its sample count and the σ multiplier, so a number can always be
traced to the stretch of history it came from and converted back to a 1σ spread. ONE COLUMN PER RUN, ordered along the
page-6 x-axis (ascending η or ascending N, i.e. `series.order`) and headed by that run's x value.

Rendering is delegated to [`plot_comparison_table_page`](@ref), so the header cells carry the
same series colours as the page-6 markers. Values print with more precision than the in-panel
annotations (a table's whole purpose); missing/absent data shows as `n/a`.
"""
function plot_heating_table_page(params_list::Vector{<:SimulationParameters},
                                 diss_stats::Vector, series, mode::Symbol;
                                 T_lo_K::Real = HALPHA_T_WINDOW_K[1],
                                 T_hi_K::Real = HALPHA_T_WINDOW_K[2])
    mode in (:eta, :resolution) ||
        error("plot_heating_table_page: mode must be :eta or :resolution, got :$mode.")

    ord = series.order                      # run indices along the x-axis (ascending η / N)
    n   = length(ord)

    # Q / Ėinj is O(1); 4 decimals resolves the small-η end, where a 2-decimal rendering rounds
    # to ±25 % (see the transcription warning in convergence.jl). The ± quotes the SAME
    # DISS_ERR_NSIGMA·σ the page-6 whiskers show, so plot and table can be read against each
    # other directly; divide by DISS_ERR_NSIGMA to recover 1σ.
    fpm(p) = !isfinite(p.mean) ? "n/a" :
             isfinite(p.sd)    ? (@sprintf "%.4f ± %.4f" p.mean DISS_ERR_NSIGMA*p.sd) :
                                 (@sprintf "%.4f" p.mean)

    # Column headers = the page-6 x coordinate of each run. An ideal run has no defined η, so in
    # :eta mode it is labelled like the legend rather than showing the floored 1e-10.
    headers = String[mode === :eta ?
                     (is_ideal_diffusivity(params_list[i].eta_ohm) ? "Ideal" :
                      format_scientific(Float64(params_list[i].eta_ohm))) :
                     string(params_list[i].nx1, "³")
                     for i in ord]

    fwin(i) = begin
        w = diss_stats[i].window
        # n > 0: a too-short fresh run keeps (cut, t_end) in `window` but averaged nothing.
        (diss_stats[i].n > 0 && all(isfinite, w)) ? (@sprintf "%.2f – %.2f" w[1] w[2]) : "n/a"
    end

    inforow(label, vals) = (kind = :value,   label = label, vals = vals,     compare = false)
    section(label)       = (kind = :section, label = label, vals = String[], compare = false)
    blank()              = (kind = :blank,   label = "",    vals = String[], compare = false)

    # One three-row block per spatial region: the two channels' Ėinj fractions and their sum.
    # `o`/`v`/`a` pick the Ohmic / viscous / combined accessor for that region.
    block(o, v, a) = _CmpRow[
        inforow("∫ηJ² dV / Ėinj",          String[fpm(o(diss_stats[i])) for i in ord]),
        inforow("∫Φ_visc dV / Ėinj",       String[fpm(v(diss_stats[i])) for i in ord]),
        inforow("∫(ηJ²+Φ_visc) dV / Ėinj", String[fpm(a(diss_stats[i])) for i in ord]),
    ]

    rows = _CmpRow[
        (kind = :title, label = mode === :eta ? "Quantity  \\  η [code]" :
                                                "Quantity  \\  N (cells/side)",
         vals = headers, compare = false),
        (kind = :rule, label = "", vals = String[], compare = false),
        inforow("Window rule",                  String[diss_window_cell(diss_stats[i]) for i in ord]),
        inforow("Averaging window  [(t-t₀)/t_eddy]", String[fwin(i) for i in ord]),
        # Window occupancy, not the per-channel sample count: a ragged .hst (restart across the
        # pgen change) leaves NaN rows that `dissipation_ratio_stats` drops channel by channel.
        inforow("Samples in window",            String[string(diss_stats[i].n) for i in ord]),
        inforow("Quoted uncertainty",           fill("±$(DISS_ERR_NSIGMA)σ", n)),
        blank(),
        section("--- Total box ---"),
        block(s -> s.ohm_tot, s -> s.visc_tot, s -> s.all_tot)...,
        blank(),
        section("--- Hα window ($(round(Int, T_lo_K))–$(round(Int, T_hi_K)) K) ---"),
        block(s -> s.ohm_win, s -> s.visc_win, s -> s.all_win)...,
    ]

    return plot_comparison_table_page(rows; n_runs = n, colors = [series.colors[i] for i in ord])
end

# Page 8 — history-curve comparison

"""
    plot_history_comparison(params_list, hst_list, series) → Figure

Build the 3- or 4-row × 1-col history comparison figure (last page): the full `.hst` time series
of every run overlaid, versus `t / t_eddy`. Rows are the volume-averaged kinetic energy density
`⟨ε_kin⟩/p₀`, the volume-averaged sonic Mach number `⟨M_s⟩`, the net cooling rate `Ėcool`, and —
when at least one run carries the [`HST_DISS_COLUMNS`](@ref) — the combined explicit dissipation
as a fraction of the injected power, `∫(ηJ² + Φ_visc)dV / Ėinj`, on a log axis clamped to
[`HEAT_RATIO_YLIMS`](@ref) with a dashed reference at 1.

That fourth row carries the same quantity as page 5's bottom-left panel, but on THIS page's
absolute `t/t_eddy` clock rather than page 5's elapsed `(t-t₀)/t_eddy`, and without the averaging
windows — so the dissipation fraction can be read against the energy, Mach and cooling histories
it belongs to. Page 5 remains the place to compare the two channels and the Hα window.

Column algebra and normalisations mirror `diagnosis.jl`'s [`plot_history`](@ref): the kinetic
energy is `(1-KE + 2-KE + 3-KE)/V_domain/p₀` and `"Mean Ms"` is a volume INTEGRAL in the pgen, so
it is divided by `V_domain` to become the volume average its label claims. Each run is normalised
by its own eddy turnover time and its own `p₀`/`V_domain`.

Runs need not start or end at the same code time: the shared x-range spans the EARLIEST start to
the LATEST end across all runs. `hst_list[i]` may be `nothing` (no history file) and individual
columns may be absent in older runs — either way that curve is simply skipped.
"""
function plot_history_comparison(params_list::Vector{<:SimulationParameters},
                                 hst_list::Vector, series;
                                 edot_ylims = (-700.0, 700.0))
    n      = length(params_list)
    colors = series.colors

    fontname       = FONT_SERIF
    label_fontsize = 16
    curve_width    = 2.5

    # Pre-pass: does ANY run carry the explicit-dissipation columns? The fourth row is created
    # only if one does. An axis holding nothing but the x-infinite `hlines!` reference has
    # autolimits that are empty in x, and the `xlims!` below would push that degenerate
    # rectangle through Makie's camera update, which asserts on it — the same trap documented
    # in `plot_dissipation_history`. Runs from a pgen that predates `hst_dissipation`, or an
    # ideal run whose columns are exact zeros, simply contribute no curve.
    diss_series = [hst_dissipation_ratios(h) for h in hst_list]
    has_diss    = any(r -> r !== nothing && any(y -> isfinite(y) && y > 0, r.all_tot),
                      diss_series)
    n_rows      = has_diss ? 4 : 3

    # Height: per-row ≈250 px; 3 rows → 800, 4 → 1050. Width matches the other pages
    # (uniform PDF pages).
    fig = Figure(size = (1340, 50 + 250 * n_rows), figure_padding = (10, 15, 10, 10),
                 fonts = (; regular = fontname, bold = fontname,
                          italic = fontname, bold_italic = fontname))

    # LINEAR axes here (not `_dist_axis_style`, which forces log10 on both axes) — copied from
    # diagnosis.jl's plot_history so the two reports' history panels look identical.
    axis_style = (
        xgridvisible = false, ygridvisible = false,
        xticksmirrored = true, yticksmirrored = true,
        xticksize = -8, yticksize = -8,
        xminorticks = IntervalsBetween(5), yminorticks = IntervalsBetween(5),
        xminorticksvisible = true, yminorticksvisible = true,
        xminorticksize = -6, yminorticksize = -6,
        xtickwidth = 1.5, ytickwidth = 1.5,
        xminortickwidth = 1.0, yminortickwidth = 1.0,
        spinewidth = 2.0,
        xlabelsize = label_fontsize, ylabelsize = label_fontsize,
        xlabelfont = fontname, ylabelfont = fontname,
        xticklabelfont = fontname, yticklabelfont = fontname,
    )

    ax_ekin = Axis(fig[1, 1]; axis_style...,
                   ylabel = L"\langle \epsilon_{\mathrm{kin}} \rangle \,/\, p_0")
    ax_mach = Axis(fig[2, 1]; axis_style...,
                   ylabel = L"\langle \mathcal{M}_s \rangle")
    ax_cool = Axis(fig[3, 1]; axis_style..., ylabel = L"\dot{E}_{\mathrm{cool}}")
    # Log y with decade-pinned ticks: Makie's default log locator is Wilkinson in log space,
    # which over the ~2.3 decades of `HEAT_RATIO_YLIMS` settles on half-decade ticks labelled
    # "10^{-0.5}". `LogTicks` keeps Makie's own 10ⁿ formatting (a bare tick vector would drop
    # it and print 0.01, 0.10, 1.00 instead). Same ylabel as page 5's row 3, so the two panels
    # are recognisably the same quantity.
    ax_diss = has_diss ?
        Axis(fig[4, 1]; axis_style...,
             ylabel = L"\int (\eta J^2 + \Phi_{\mathrm{visc}}) \, dV \,/\, \dot{E}_{\mathrm{inj}}",
             yscale = log10, yticks = LogTicks(-10:10)) : nothing

    # Whether the fourth row exists depends on the runs, so the x label and tick labels go by
    # POSITION: only the bottom panel is labelled, the rest share its (linked) x-axis.
    all_axes = filter(!isnothing, (ax_ekin, ax_mach, ax_cool, ax_diss))
    for ax in all_axes[1:end-1]
        ax.xticklabelsvisible = false
    end
    all_axes[end].xlabel = L"t / t_{\mathrm{eddy}}"

    # Dissipation = injection reference, drawn before the loop so the curves sit on top of it.
    has_diss && hlines!(ax_diss, [1.0]; color = :gray40, linewidth = 1.5, linestyle = :dash)

    # Overlay every run; track the union of their time spans for the shared x-range
    t_lo, t_hi = Inf, -Inf
    for i in 1:n
        hst = hst_list[i]
        hst === nothing && continue
        # `hasproperty` rather than `"c" in names(hst)`: `names` is resolved from global scope at
        # call time, so any caller-defined global named `names` would shadow DataFrames.names.
        has(c) = hasproperty(hst, Symbol(c))
        has("time") || continue

        p        = params_list[i]
        t_norm   = hst[:, "time"] ./ eddy_turnover_time(p)   # each run by its OWN t_eddy
        isempty(t_norm) && continue
        t_lo     = min(t_lo, minimum(t_norm))
        t_hi     = max(t_hi, maximum(t_norm))
        V_domain = p.Lx1 * p.Lx2 * p.Lx3

        if has("1-KE") && has("2-KE") && has("3-KE")
            ekin = (hst[:, "1-KE"] .+ hst[:, "2-KE"] .+ hst[:, "3-KE"]) ./ V_domain ./ p.pgas0
            lines!(ax_ekin, t_norm, ekin; color = colors[i], linewidth = curve_width)
        end
        if has("Mean Ms")   # pgen writes a volume INTEGRAL → divide by V for the average
            lines!(ax_mach, t_norm, hst[:, "Mean Ms"] ./ V_domain;
                   color = colors[i], linewidth = curve_width)
        end
        if has("Edot cool")
            lines!(ax_cool, t_norm, hst[:, "Edot cool"]; color = colors[i], linewidth = curve_width)
        end
        # Combined explicit dissipation, already Ėinj-normalised in the pgen — nothing to
        # divide here. A log axis cannot draw y ≤ 0 and the ratio is exactly 0 until the seed
        # field amplifies, so blank the non-positive samples: the curve simply begins where it
        # first becomes positive instead of warning per point.
        r = diss_series[i]
        if has_diss && r !== nothing
            lines!(ax_diss, t_norm, [(isfinite(y) && y > 0) ? y : NaN for y in r.all_tot];
                   color = colors[i], linewidth = curve_width)
        end
    end

    linkxaxes!(all_axes...)
    if isfinite(t_lo) && isfinite(t_hi) && t_hi > t_lo
        for ax in all_axes
            xlims!(ax, t_lo, t_hi)   # earliest start → latest end, across all runs
        end
    end

    # Ėcool opens with a startup transient ~2 orders of magnitude larger than the saturated
    # signal (≈ -2e4 at t=0), which would autoscale the whole panel into a flat line at 0.
    # Clamp as diagnosis.jl's plot_history does; pass `edot_ylims = nothing` to autoscale.
    edot_ylims === nothing || ylims!(ax_cool, edot_ylims...)

    # Fixed range shared with pages 5–6 (and diagnosis.jl's history page), so the same curve is
    # read against the same gridlines everywhere; without it the ~10-decade spin-up from the
    # seed field would swallow the saturated state.
    has_diss && ylims!(ax_diss, HEAT_RATIO_YLIMS...)

    leg_elems  = [LineElement(color = colors[i], linewidth = curve_width) for i in series.order]
    leg_labels = [series.labels[i] for i in series.order]
    Legend(fig[1:n_rows, 2], leg_elems, leg_labels;
           tellheight = false, framevisible = false, labelsize = label_fontsize,
           patchsize = (20, 2), labelfont = fontname)

    colgap!(fig.layout, 5)
    rowgap!(fig.layout, 5)

    return fig
end

# Main

"""
    compare_history(run_names; mode = :eta)

Render only the history-based pages (original pages 5–8 for an η scan), and save
their printed measurements beside the PDF. Reads each run's athinput and .hst;
never loads a snapshot, cooling table, or FFT plan. The averaging estimator is
exactly the one used by the full comparison.

CLI: `julia --project=. compare_spectrum.jl --history-only --mode=eta RUN ...`
"""
function compare_history(run_names::Vector{String}; mode::Symbol = :eta)
    isempty(run_names) && error("--history-only requires at least one run name")
    job_dirs = resolve_job_dir.(run_names)
    input_paths = map(job_dirs) do jd
        inputs = filter(f -> startswith(f, "athinput"), readdir(jd))
        length(inputs) == 1 || error("Expected exactly one athinput in $jd")
        joinpath(jd, only(inputs))
    end
    params_list = [SimulationParameters(p; verbose = false) for p in input_paths]
    hst_list = read_hst.(job_dirs)
    series = run_series(run_names, params_list, mode)
    stats = dissipation_ratio_stats.(params_list, hst_list)
    stem = joinpath(first(job_dirs), "compare_spectrum_$(mode)_$(length(run_names))runs_history")
    report = sprint() do io
        println(io, "compare_spectrum.jl: history-only comparison, mode = :$mode")
        println(io, "Ratios are already normalized by injected power in the .hst.")
        println(io, "Bars = ±$(DISS_ERR_NSIGMA) sample standard deviations (temporal scatter, not standard error).")
        for i in series.order
            p, h, st = params_list[i], hst_list[i], stats[i]
            st.n > 1 || error("$(run_names[i]): no usable averaging window")
            t = Float64.(h[!, "time"])
            all(diff(t) .> 0) || error("$(run_names[i]): history times must be strictly increasing")
            hst_path = joinpath(job_dirs[i], only(filter(f -> endswith(f, ".hst"), readdir(job_dirs[i]))))
            te = eddy_turnover_time(p)
            sel = elapsed_teddy(p, t) .>= st.window[1]
            @printf(io, "\n%s  N=%d  eta=%.8g  nu=%.8g  t_eddy=%.10g code\n",
                    run_names[i], p.nx1, p.eta_ohm, p.nu_iso, te)
            println(io, "  athinput SHA256: ", bytes2hex(sha256(read(input_paths[i]))))
            println(io, "  .hst SHA256:     ", bytes2hex(sha256(read(hst_path))))
            @printf(io, "  record code time: %.8f .. %.8f (%d samples)\n", first(t), last(t), length(t))
            @printf(io, "  window elapsed t_eddy: %.8f .. %.8f [%s], n=%d\n",
                    st.window[1], st.window[2], diss_window_cell(st), st.n)
            @printf(io, "  selected code time: %.8f .. %.8f; absolute t/t_eddy: %.8f .. %.8f\n",
                    first(t[sel]), last(t[sel]), first(t[sel])/te, last(t[sel])/te)
            println(io, "  channel       mean ± 3sigma       mean (full precision)  sigma (full precision)")
            for field in (:ohm_tot, :visc_tot, :all_tot, :ohm_win, :visc_win, :all_win)
                v = getfield(st, field)
                @printf(io, "  %-9s  %.4f ± %.4f       %.12g  %.12g\n",
                        string(field), v.mean, DISS_ERR_NSIGMA*v.sd, v.mean, v.sd)
            end
        end
    end
    print(report)
    write(stem * ".txt", report)
    figs = Any[plot_dissipation_history(params_list, hst_list, stats, series)]
    if mode in (:eta, :resolution)
        push!(figs, plot_heating_scaling(params_list, stats, series, mode))
        push!(figs, plot_heating_table_page(params_list, stats, series, mode))
    end
    push!(figs, plot_history_comparison(params_list, hst_list, series))
    mktempdir() do tmpdir
        outfile = joinpath(tmpdir, "comparison.pdf")
        for (k, fig) in enumerate(figs)
            # Finalize text/legend extents before export, including long η labels.
            resize_to_layout!(fig)
            page = joinpath(tmpdir, "page$k.pdf")
            save(page, fig; pt_per_unit = 1)
            append_pdf!(outfile, page; cleanup = true)
        end
        cp(outfile, stem * ".pdf"; force = true)
    end
    println("Saved → ", stem, ".pdf and .txt")
    return stats
end

function main(args = ARGS)
    configure_runtime()   # BLAS=1 + NUMA thread pinning on Linux (see field_deriver.jl)

    if "--history-only" in args
        mode_args = filter(a -> startswith(a, "--mode="), args)
        mode = isempty(mode_args) ? :eta : Symbol(split(only(mode_args), '='; limit = 2)[2])
        unknown = filter(a -> startswith(a, "--") && a != "--history-only" && !startswith(a, "--mode="), args)
        isempty(unknown) || error("Unknown options: $(join(unknown, ", "))")
        return compare_history(filter(a -> !startswith(a, "--"), args); mode = mode)
    end
    isempty(args) || error("Use --history-only --mode=eta RUN ... or no arguments for the full comparison")

    # Configuration
    # List the runs to compare (listed order = data / table-column order; any number).
    # `resolve_job_dir` picks the right data root automatically (local
    # `../Data/<name>` or Stampede3 `$SCRATCH/<name>`); see machine.jl.
    run_names = [
        "512_ideal",
        "512_eta1e-4",
        "512_eta3e-4",
        "512_eta4e-4",
        "512_eta6e-4",
        "512_eta1e-3",
        "512_eta1.5e-3",
        "512_eta2e-3",
        "512_eta3e-3"
    ]

    # Comparison mode → how curve colours and legend labels are assigned:
    # :normal     — one categorical colour per run (listed order); legend = run names.
    # :eta        — colour encodes η_ohm (brighter ⇒ lower η); legend = η values (η-sorted).
    # :resolution — colour encodes resolution (brighter ⇒ finer); legend = N³ (N-sorted).
    # :eta and :resolution additionally emit pages 6–7 (dissipation channels vs η or N, and
    # their table); the dissipation-ratio history (page 5) is emitted in every mode.
    comparison_mode = :eta

    # Page-2 ratio panels (E/E_ref, M/M_ref) are taken relative to this run
    # (index into `run_names`; e.g. set to the best-resolved / baseline run).
    ref_idx = 1

    n_runs = length(run_names)
    n_runs >= 1 || error("run_names is empty.")
    1 <= ref_idx <= n_runs || error("ref_idx = $ref_idx is out of range 1:$n_runs.")

    job_dirs = resolve_job_dir.(run_names)
    println("Comparing $n_runs run(s)  [mode = :$comparison_mode, ratio ref = run$ref_idx]:")
    for (i, (nm, jd)) in enumerate(zip(run_names, job_dirs))
        println("  run$i : $nm\n         $jd")
    end

    # Load last snapshot, heating/cooling config, and cooling table per run
    params_list = SimulationParameters[]
    data_list   = Dict[]
    for (i, jd) in enumerate(job_dirs)
        println("\nLoading run$i …")
        p, d, _ = load_last_snapshot(jd)
        push!(params_list, p); push!(data_list, d)
    end
    hc_list = [load_heatcool_params(jd) for jd in job_dirs]
    # Each run carries its own '*_cooling.txt'; the page-4 ratio denominator is that
    # run's own Townsend nₑn_H Λ rate.
    cool_list = [read_cool_table(find_cool_table(jd)) for jd in job_dirs]

    # Full .hst history per run: pages 5–8 all read it, so load it up front
    hst_list = Any[]
    for (i, jd) in enumerate(job_dirs)
        push!(hst_list, try
            read_hst(jd)
        catch err
            @warn "run$i: no readable history file in $jd — skipping its history curves" exception = err
            nothing
        end)
    end

    # Series colours + legend labels for the chosen comparison mode
    series = run_series(run_names, params_list, comparison_mode)

    # Compute spectra (parallel over the 2·n_runs (run × channel) units)
    # Each FFT + smoothing is independent; runs share the shape-keyed FFT plan cache.
    # FFTW bakes its thread count at plan creation, so set it before warming the
    # plan(s) (memory-capped: many-small-FFTs vs few-big-FFTs regime switch).
    println("\nComputing kinetic + magnetic spectra ($(2 * n_runs) units) …")
    spec_units = [(i, e) for i in 1:n_runs for e in (:kinetic, :magnetic)]   # Vector: tmap needs an array
    max_ncells = maximum(p.nx1 * p.nx2 * p.nx3 for p in params_list)
    nts = safe_ntasks(max_ncells * 80;
                      reserved = resident_bytes([(data = d,) for d in data_list]),
                      cap = min(length(spec_units), Threads.nthreads()))
    FFTW.set_num_threads(max(1, Threads.nthreads() ÷ nts))   # set BEFORE warming the plan(s)
    for shp in unique([(p.nx1, p.nx2, p.nx3) for p in params_list])
        warm_fft_plan(shp...)
    end
    specs = tmap(spec_units; ntasks = nts) do (i, e)
        compute_compensated_spectrum(params_list[i], data_list[i], e)   # (kn, cE, kn_s, cE_s)
    end
    FFTW.set_num_threads(1)   # restore
    kin_specs = Vector{Any}(undef, n_runs)
    mag_specs = Vector{Any}(undef, n_runs)
    for ((i, e), s) in zip(spec_units, specs)
        e === :kinetic ? (kin_specs[i] = s) : (mag_specs[i] = s)
    end

    # Page 1: parameter table (differences in red; headers tinted by series colour)
    println("\nRendering parameter-comparison table …")
    cmp_rows  = build_comparison_rows(run_names, params_list, hc_list)
    fig_table = plot_comparison_table_page(cmp_rows; n_runs = n_runs, colors = series.colors)

    # Page 2: 2×2 spectrum figure (overlays + ratios vs run[ref_idx])
    println("Rendering spectrum-comparison figure …")
    fig_spec = plot_spectrum_comparison(params_list, kin_specs, mag_specs, series; ref_idx = ref_idx)

    # Compute temperature-binned profiles ONCE per run (V & M); pages 3 & 4 reuse.
    println("\nComputing temperature-binned distributions (last snapshot, $(2 * n_runs) weightings) …")
    bv = [binned_distribution(params_list[i], data_list[i], :volume, cool_list[i]) for i in 1:n_runs]
    bm = [binned_distribution(params_list[i], data_list[i], :mass,   cool_list[i]) for i in 1:n_runs]

    # Page 3: temperature-binned distribution comparison
    println("Rendering distribution-comparison figure …")
    fig_dist = plot_distribution_comparison(bv, bm, series)

    # Page 4: heating channels + heating-to-cooling ratios
    println("Rendering heating-comparison figure …")
    fig_heat = plot_heating_comparison(bv, bm, series)

    # Time-average the .hst dissipation fractions over each run's saturated window.
    # ONE computation feeding pages 5 (the shaded windows), 6 (points ± bars) and 7.
    diss_stats = [dissipation_ratio_stats(params_list[i], hst_list[i]) for i in 1:n_runs]
    for i in 1:n_runs
        st = diss_stats[i]
        if st.rule === :too_short
            @warn "run$i ($(run_names[i])): starts at t = 0 but its .hst ends at (t-t₀)/t_eddy = " *
                  "$(round(st.window[2]; digits = 2)), not past the $(_diss_spinup_str()) t_eddy " *
                  "spin-up cut — no saturated window, so its dissipation points will be blank."
        elseif st.n == 0
            @warn "run$i ($(run_names[i])): no usable explicit-dissipation history (the " *
                  "$(join(values(HST_DISS_COLUMNS), ", ")) columns are missing or empty, or the " *
                  "time column is non-finite) — its dissipation points will be blank."
        else
            @printf("  run%d: averaging %d .hst samples over (t-t₀)/t_eddy = %.2f – %.2f  [%s]\n",
                    i, st.n, st.window[1], st.window[2], diss_window_cell(st))
        end
    end

    # Page 5: dissipation-ratio history (all modes)
    println("Rendering dissipation-history figure (page 5) …")
    fig_dhist = plot_dissipation_history(params_list, hst_list, diss_stats, series)

    # Page 6 (only :eta / :resolution): dissipation channels vs η or N
    fig_scal = nothing
    fig_htab = nothing
    if comparison_mode in (:eta, :resolution)
        println("Rendering dissipation-channel figure (page 6) …")
        fig_scal = plot_heating_scaling(params_list, diss_stats, series, comparison_mode)
        # Page 7: the same data points as a table (exact numbers, x-axis = columns).
        println("Rendering dissipation-table page (page 7) …")
        fig_htab = plot_heating_table_page(params_list, diss_stats, series, comparison_mode)
    end

    # Final page: history-curve comparison (⟨ε_kin⟩/p₀, ⟨M_s⟩, Ėcool vs t/t_eddy)
    println("Rendering history-comparison figure (page $(fig_scal === nothing ? 6 : 8)) …")
    fig_hist = plot_history_comparison(params_list, hst_list, series)

    # Assemble multi-page PDF (saved into run[1]'s job directory)
    outfile = joinpath(job_dirs[1], "compare_spectrum_$(comparison_mode)_$(n_runs)runs.pdf")
    isfile(outfile) && rm(outfile)

    # Pages 1–5 and the history page always; the dissipation-channel page + its table only for
    # :eta / :resolution (the table sits directly below the page it tabulates).
    figs = Any[fig_table, fig_spec, fig_dist, fig_heat, fig_dhist]
    fig_scal === nothing || push!(figs, fig_scal)
    fig_htab === nothing || push!(figs, fig_htab)
    push!(figs, fig_hist)

    tmpdir = mktempdir()
    for (k, fg) in enumerate(figs)
        tmp = joinpath(tmpdir, "page$(k).pdf")
        save(tmp, fg, pt_per_unit = 1)
        append_pdf!(outfile, tmp, cleanup = true)
    end

    println("\nSaved → $outfile")
end

# Run if executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
