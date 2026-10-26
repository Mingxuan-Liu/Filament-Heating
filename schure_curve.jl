# Construct the Schure cooling table used by the Townsend cooling solver.
# Schure Lambda_hd is normalized to n_H^2. Convert to the solver's fixed
# n_e n_H convention with Lambda_table = Lambda_hd * 2X/(1+X).
# The low-temperature electron fraction is chosen for continuity at 10^4 K.
# Above the cap intersection, use a T^alpha_hi branch with alpha_hi > 2
# for an isobarically stable hot equilibrium.
#
# Inputs: setups/schure_cie_table2.txt and setups/schure_dm72_lowT_table3.txt.
# Outputs: setups/cooling_tables/icm_schure_cooling.txt and a diagnostic PDF.
# Runtime production analysis uses each run's own cooling table.

using Printf
using CairoMakie

if !@isdefined(_FILE_READER_LOADED)
    include("file_reader.jl")
    const _FILE_READER_LOADED = true
end

if !@isdefined(_PARAMETERS_LOADED)
    include("parameters.jl")
    const _PARAMETERS_LOADED = true
end

# Schure Table 3 (low-T, Dalgarno & McCray 1972) reader + interpolation

"""
    SchureTable

Low-temperature (T < 1e4 K) cooling table from Schure+09 Table 3.

Fields
- `logT`  : log10(T[K])               (length N, ascending)
- `logfi` : log10(f_i), f_i = n_e/n_H  (length M, ascending; the tabulated columns)
- `logL`  : log10(Lambda_hd[erg s^-1 cm^3]), size (N, M)
"""
struct SchureTable
    logT::Vector{Float64}
    logfi::Vector{Float64}
    logL::Matrix{Float64}
end

"""
    read_schure_table(path) -> SchureTable

Read ./setups/schure_dm72_lowT_table3.txt. Columns:
`log10_T  T_K  log10_Lambda_hd(fi=1e-4) (1e-3) (1e-2) (1e-1)`. Comment lines start with `#`.
"""
function read_schure_table(path::AbstractString)
    isfile(path) || error("Schure Table 3 not found: $(path)")
    logT = Float64[]
    rows = Vector{Float64}[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            cols = split(s)
            length(cols) >= 6 || error("Malformed Table 3 row: \"$s\"")
            push!(logT, parse(Float64, cols[1]))
            push!(rows, [parse(Float64, cols[j]) for j in 3:6])  # cols[2]=T_K (redundant)
        end
    end
    isempty(logT) && error("No data rows in $(path)")
    logfi = [-4.0, -3.0, -2.0, -1.0]   # f_i = 1e-4, 1e-3, 1e-2, 1e-1
    logL = permutedims(reduce(hcat, rows))  # (N, 4)
    @assert size(logL, 2) == length(logfi)
    @assert issorted(logT) "Table 3 logT column must be ascending"
    return SchureTable(logT, logfi, logL)
end

# Schure Table 2 (CIE, SPEX) reader

"""
    CIETable

Schure+09 Table 2 (collisional-ionization-equilibrium cooling, T >= 1e4 K).

Fields (all length N, `logT` ascending)
- `logT`  : log10(T[K])
- `logLN` : log10(Lambda_N[erg s^-1 cm^3])    (rate = n_e n_H Lambda_N)
- `logLhd`: log10(Lambda_hd[erg s^-1 cm^3])   (rate = n_H^2 Lambda_hd, = (n_e/n_H) Lambda_N)
- `ne_nH` : CIE electron-to-hydrogen ratio
"""
struct CIETable
    logT::Vector{Float64}
    logLN::Vector{Float64}
    logLhd::Vector{Float64}
    ne_nH::Vector{Float64}
end

"""
    read_cie_table(path) -> CIETable

Read ./setups/schure_cie_table2.txt. Columns:
`log10_T  T_K  log10_Lambda_N  log10_Lambda_hd  ne_nH`. Comment lines start with `#`.
"""
function read_cie_table(path::AbstractString)
    isfile(path) || error("Schure CIE Table 2 not found: $(path)")
    logT = Float64[]; logLN = Float64[]; logLhd = Float64[]; ne = Float64[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            cols = split(s)
            length(cols) >= 5 || error("Malformed Table 2 row: \"$s\"")
            push!(logT,   parse(Float64, cols[1]))
            push!(logLN,  parse(Float64, cols[3]))
            push!(logLhd, parse(Float64, cols[4]))
            push!(ne,     parse(Float64, cols[5]))
        end
    end
    isempty(logT) && error("No data rows in $(path)")
    @assert issorted(logT) "Table 2 logT column must be ascending"
    return CIETable(logT, logLN, logLhd, ne)
end

"""
    _interp1(x, xs, ys)

Linear interpolation of `ys(xs)` at `x`, clamped to the endpoints. `xs` ascending.
"""
function _interp1(x::Real, xs::AbstractVector, ys::AbstractVector)
    n = length(xs)
    x <= xs[1] && return ys[1]
    x >= xs[n] && return ys[n]
    i = searchsortedlast(xs, x)
    i = clamp(i, 1, n - 1)
    t = (x - xs[i]) / (xs[i+1] - xs[i])
    return ys[i] + t * (ys[i+1] - ys[i])
end

"""
    schure_logLambda(tab, logT_q, logfi_q)

log10(Lambda_hd) at (log T, log f_i) from Table 3 by bilinear interpolation: linear in
log T within each f_i column, then linear across log f_i. Clamped to the table ranges.
"""
function schure_logLambda(tab::SchureTable, logT_q::Real, logfi_q::Real)
    cols = [ _interp1(logT_q, tab.logT, @view tab.logL[:, j]) for j in eachindex(tab.logfi) ]
    return _interp1(logfi_q, tab.logfi, cols)
end

"""
    find_logfi(tab, logT_anchor, logLambda_target)

Find log10(f_i) such that Table-3 Lambda_hd(T_anchor, f_i) == Lambda_target, by inverting
the (monotone-increasing) Lambda_hd vs log f_i relation at `logT_anchor`.
Errors if the target lies outside the tabulated f_i range (no extrapolation).
"""
function find_logfi(tab::SchureTable, logT_anchor::Real, logLambda_target::Real)
    cols = [ _interp1(logT_anchor, tab.logT, @view tab.logL[:, j]) for j in eachindex(tab.logfi) ]
    issorted(cols) || error("Lambda_hd not monotone in f_i at log T = $(logT_anchor); cannot invert")
    (logLambda_target < cols[1] || logLambda_target > cols[end]) &&
        error("target Lambda (log10=$(round(logLambda_target,digits=4))) outside Table-3 f_i range " *
              "[$(round(cols[1],digits=4)), $(round(cols[end],digits=4))] at log T = $(logT_anchor)")
    return _interp1(logLambda_target, cols, tab.logfi)  # invert: x=logL, y=logfi
end

# Main

function generate_schure_curve(;
    # composition / convention
    X           = 0.7,          # hydrogen mass fraction (matches cooling.hpp)
    # engineered hot cap (pins the stable hot equilibrium, as in cooling_curve.jl)
    T_hot       = 3.5e7,        # hot stable equilibrium [K] (~3 keV ICM)
    alpha_hi    = 10.0,         # cap slope (MUST be > 2 for a stable hot equilibrium)
    heat_frac   = 0.4,          # Ė = f * (n_e n_H Lambda_table)(T0) = f * NE_NH * n0^2 * Lambda_table(T0) (0.4 for fiducial, 0.8 for testing)
    # grafting / ionization
    T_split     = 1.0e4,        # Table 3 (below) <-> Table 2 CIE (above)
    fi_cold     = nothing,      # f_i for T < T_split; `nothing` => derive by continuity at T_split
    # table grid
    n_points    = 150,
    T_min       = 1.0e2,
    T_max       = 3.5e8,        # engineered cap covers the top, so Table-2 ceiling is irrelevant
    # input / output paths
    table3_path = "./setups/schure_dm72_lowT_table3.txt",
    table2_path = "./setups/schure_cie_table2.txt",
    table_path  = "./setups/cooling_tables/icm_schure_cooling.txt",
    ppl_ref_path= "./setups/cooling_tables/icm_ppl_cooling.txt",  # for the dashed comparison only
    save_plot   = true,
    plot_dir    = "./results/",
    plot_name   = "schure_curve.pdf",
    job_dir     = resolve_job_dir("256_eta5e-3_kappa0"),
)

    # Simulation unit anchors: T0, n0
    athinput_files = filter(f -> startswith(f, "athinput"), readdir(job_dir))
    isempty(athinput_files) && error("No athinput file found in $(job_dir)")
    params = SimulationParameters(joinpath(job_dir, athinput_files[1]); verbose=false)
    T0 = params.temp0_cgs
    n0 = params.n0_cgs

    alpha_hi > 2.0 || error("alpha_hi = $(alpha_hi) must be > 2 for a stable hot equilibrium")

    # Convention factor: Lambda_table = Lambda_hd / (n_e/n_H)_FI = Lambda_hd * 2X/(1+X)
    conv = 2X / (1 + X)

    # Read Schure tables
    tab3 = read_schure_table(table3_path)   # Table 3 (DM72, f_i grid), T < 1e4 K
    cie  = read_cie_table(table2_path)      # Table 2 (CIE), T >= 1e4 K

    # interpolation sanity: readers recover tabulated nodes
    @assert isapprox(schure_logLambda(tab3, tab3.logT[10], tab3.logfi[2]), tab3.logL[10, 2]; atol=1e-9) #=
        =# "Table-3 interpolation node-recovery failed"
    @assert isapprox(_interp1(cie.logT[20], cie.logT, cie.logLhd), cie.logLhd[20]; atol=1e-9) #=
        =# "Table-2 interpolation node-recovery failed"

    # Fail loudly rather than silently clamp/extrapolate beyond the Schure data coverage
    # (_interp1 clamps to endpoints; these guards keep the grid strictly inside both tables).
    T_min >= 10.0^tab3.logT[1] ||
        error("T_min=$(T_min) K below Table 3 floor $(round(10.0^tab3.logT[1]))K (would extrapolate)")
    (10.0^cie.logT[1] <= T_split) ||
        error("T_split=$(T_split) K below Table 2 floor $(round(10.0^cie.logT[1]))K")
    if !isnothing(fi_cold)
        tab3.logfi[1] <= log10(fi_cold) <= tab3.logfi[end] ||
            error("fi_cold=$(fi_cold) outside Table-3 f_i grid [$(10.0^tab3.logfi[1]), $(10.0^tab3.logfi[end])]")
    end

    # Cold-branch ionization fraction f_i (continuity at T_split)
    logLhd_split_cie = _interp1(log10(T_split), cie.logT, cie.logLhd)  # CIE Lambda_hd at 1e4 K
    logfi_star = isnothing(fi_cold) ?
        find_logfi(tab3, log10(T_split), logLhd_split_cie) : log10(fi_cold)
    fi_star = 10.0^logfi_star

    # log10(Lambda_hd) of the Schure data at any T (Table 3 below T_split, Table 2 above)
    schure_logLhd(T::Real) = log10(T) < log10(T_split) ?
        schure_logLambda(tab3, log10(T), logfi_star) : _interp1(log10(T), cie.logT, cie.logLhd)
    # convention-corrected table value of the (physical) Schure curve
    L_schure(T::Real) = conv * 10.0^schure_logLhd(T)

    # Engineered hot cap: pin a stable equilibrium at T_hot, find turning point T_hi
    Lambda_T0  = L_schure(T0)                                  # heating-balance reference
    Lambda_eq(T::Real) = heat_frac * Lambda_T0 * (T / T0)^2    # isobaric heating parabola
    Lambda_eq_hot = Lambda_eq(T_hot)
    Lambda_eng(T::Real) = Lambda_eq_hot * (T / T_hot)^alpha_hi  # cap power law (slope alpha_hi)

    # T_hi = highest crossing of the cap with the Schure curve in (T0, T_hot)
    capdiff(T) = Lambda_eng(T) - L_schure(T)
    Tscan = 10 .^ range(log10(T0), log10(T_hot), length=4000)
    cross_idx = findall(i -> sign(capdiff(Tscan[i])) != sign(capdiff(Tscan[i+1])), 1:length(Tscan)-1)
    isempty(cross_idx) && error("engineered cap does not intersect the Schure curve in (T0, T_hot)")
    i_hi = cross_idx[end]                         # highest crossing below T_hot
    lo_hi, hi_hi = Tscan[i_hi], Tscan[i_hi+1]
    s0 = sign(capdiff(lo_hi))
    for _ in 1:80
        mid = sqrt(lo_hi * hi_hi)
        (sign(capdiff(mid)) == s0) ? (lo_hi = mid) : (hi_hi = mid)
    end
    T_hi = sqrt(lo_hi * hi_hi)
    T0 < T_hi < T_hot || error("T_hi = $(T_hi) not in (T0, T_hot)")

    # Final combined cooling function
    Lambda_of(T::Real) = T >= T_hi ? Lambda_eng(T) : L_schure(T)

    # Continuity checks
    # at T_split: the cold (Table 3 @ f_i) and CIE (Table 2) log Lambda_hd must coincide by the
    # f_i continuity construction -- check the log quantity f_i was solved for, to ~machine precision.
    @assert isapprox(schure_logLambda(tab3, log10(T_split), logfi_star), logLhd_split_cie; atol=1e-9) #=
        =# "f_i continuity at T_split failed (cold Table-3 != CIE Table-2 Lambda_hd at 1e4 K)"
    @assert T_hi <= 10.0^cie.logT[end] "T_hi above Table 2 ceiling (would extrapolate CIE)"
    @assert isapprox(Lambda_eng(T_hi), L_schure(T_hi); rtol=1e-4) "discontinuity at T_hi"

    # Build + write the table (Athena++ Townsend format: T, Lambda, Gamma)
    T_arr = 10 .^ range(log10(T_min), log10(T_max), length=n_points)
    Lambda_arr = Lambda_of.(T_arr)
    Gamma_arr  = zeros(n_points)
    @assert all(>(0), Lambda_arr) && all(isfinite, Lambda_arr) "non-positive/NaN Lambda in table"

    mkpath(dirname(table_path))
    open(table_path, "w") do io
        println(io, "# ICM cooling table built entirely from Schure et al. 2009 (A&A 508,751)")
        println(io, "#   T < 1e4 K  : Table 3 (Dalgarno & McCray 1972) at fixed f_i (continuity)")
        println(io, "#   1e4<=T<T_hi: Table 2 (SPEX, collisional ionization equilibrium)")
        println(io, "#   T >= T_hi  : engineered cap Lambda_eq(T_hot)*(T/T_hot)^alpha_hi (pins hot eq.)")
        println(io, "# Convention: solver applies eps = n_e n_H Lambda (fully-ionized n_e); table value")
        @printf(io, "#   Lambda = Lambda_hd * conv, conv = 2X/(1+X) = %.5f  (X = %.2f)\n", conv, X)
        @printf(io, "# T0 = %.2e K, n0 = %.3f cm^-3, Lambda(T0) = %.4e erg cm^3 s^-1\n", T0, n0, Lambda_T0)
        @printf(io, "# f_i (cold, T<1e4) = %.4e (log10 = %.4f)\n", fi_star, logfi_star)
        @printf(io, "# T_split = %.2e K, T_hi = %.4e K, T_hot = %.2e K, alpha_hi = %.1f, heat_frac = %.2f\n",
                T_split, T_hi, T_hot, alpha_hi, heat_frac)
        println(io, "# T [K]   Cooling [erg cm^3 s^-1]   Heating [erg s^-1] ")
        for i in 1:n_points
            @printf(io, "%.6e %.6e %.6e \n", T_arr[i], Lambda_arr[i], Gamma_arr[i])
        end
    end
    println("  Table written: $(table_path)")

    # Equilibria of the combined curve vs the uniform-heating parabola
    dlnL_dlnT(T) = begin
        h = 1e-3
        (log(Lambda_of(T*(1+h))) - log(Lambda_of(T*(1-h)))) / (log(1+h) - log(1-h))
    end
    Tq = 10 .^ range(log10(T_min), log10(T_max), length=6000)
    g = [Lambda_of(T) - Lambda_eq(T) for T in Tq]
    equilibria = NamedTuple{(:T,:slope,:stable),Tuple{Float64,Float64,Bool}}[]
    for i in 1:length(Tq)-1
        if g[i] == 0 || sign(g[i]) != sign(g[i+1])
            lo, hi = Tq[i], Tq[i+1]; s0 = sign(g[i])
            for _ in 1:60
                mid = sqrt(lo*hi)
                (sign(Lambda_of(mid)-Lambda_eq(mid)) == s0) ? (lo = mid) : (hi = mid)
            end
            Tc = sqrt(lo*hi); sl = dlnL_dlnT(Tc)
            push!(equilibria, (T=Tc, slope=sl, stable = sl > 2.0))
        end
    end

    # Plot (two panels), normalized by T0 and Lambda(T0)
    T_plot = 10 .^ range(log10(max(T_min,30.0)/T0), log10(T_max/T0), length=900)
    T_abs  = T_plot .* T0
    seg(T) = T < T_split ? :cold : (T < T_hi ? :cie : :cap)

    Lam_norm = [Lambda_of(T)/Lambda_T0 for T in T_abs]
    # PPL reference (dashed) from the old table, if present
    have_ppl = isfile(ppl_ref_path)
    ppl_norm = have_ppl ? begin
        ref = read_cool_table(ppl_ref_path)
        [interp_cool_table(ref, T; column="Lambda")/Lambda_T0 for T in T_abs]
    end : Float64[]
    # tabulated Table-3 f_i grid curves (T < T_split only)
    fi_curves = [[ (T < T_split ? conv*10.0^schure_logLambda(tab3, log10(T), lf) : NaN)/Lambda_T0
                   for T in T_abs ] for lf in tab3.logfi]

    P_ratios   = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    heat_curves = [heat_frac .* T_plot.^2 ./ Pf^2 for Pf in P_ratios]
    P_eq = [ T_plot[i]*sqrt(heat_frac*Lambda_T0/Lambda_of(T_abs[i])) for i in eachindex(T_plot) ]

    n_P = length(P_ratios)
    lerp_color(t) = RGBf(0.93 + (0.55-0.93)*t, 0.49 + (0.35-0.49)*t, 0.19 + (0.75-0.19)*t)
    P_colors = [lerp_color((i-1)/(n_P-1)) for i in 1:n_P]
    fi_color(t) = RGBf(0.20 + (0.30-0.20)*t, 0.55 + (0.20-0.55)*t, 0.85 + (0.55-0.85)*t)
    fi_colors = [fi_color((j-1)/(length(tab3.logfi)-1)) for j in eachindex(tab3.logfi)]

    seg_color = Dict(:cold=>RGBf(0.15,0.45,0.75), :cie=>:black, :cap=>RGBf(0.80,0.25,0.20))

    fig = Figure(size = (560, 700), fontsize = 15, figure_padding = (5, 10, 5, 10))

    ax1 = Axis(fig[1, 1],
        ylabel = L"\Lambda\;/\;\Lambda(T_0)\quad,\quad \dot{E}/(n_e n_H)/\Lambda(T_0)",
        yscale = log10, xscale = log10,
        limits = (T_plot[1], T_plot[end], 1e-7, 1e5),
        xticklabelsvisible = false,
        xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        yminorticksvisible = true, yminorticks = IntervalsBetween(9),
        xticksize = 6, xminorticksize = 3, yticksize = 6, yminorticksize = 3,
        xtickalign = 1, ytickalign = 1, xminortickalign = 1, yminortickalign = 1,
        xticksmirrored = true, yticksmirrored = true,
        xgridvisible = false, ygridvisible = false, spinewidth = 1.5,
    )
    for j in 1:n_P
        lines!(ax1, T_plot, heat_curves[j], color = P_colors[j], linewidth = 1.1)
    end
    for (j, lf) in enumerate(tab3.logfi)
        lines!(ax1, T_plot, fi_curves[j], color = fi_colors[j], linewidth = 1.0, linestyle = :dot)
    end
    if have_ppl
        lines!(ax1, T_plot, ppl_norm, color = (:gray55, 0.9), linewidth = 1.6, linestyle = :dash)
    end
    # combined curve, colored by segment
    for sgn in (:cold, :cie, :cap)
        ys = [seg(T)==sgn ? Lambda_of(T)/Lambda_T0 : NaN for T in T_abs]
        lines!(ax1, T_plot, ys, color = seg_color[sgn], linewidth = 2.8)
    end
    # guides + equilibria
    vlines!(ax1, [T_split/T0, T_hi/T0, T_hot/T0], color = (:gray70, 0.7),
            linewidth = 0.9, linestyle = :dashdot)
    for e in equilibria
        scatter!(ax1, [e.T/T0], [Lambda_of(e.T)/Lambda_T0], markersize = 14,
                 color = e.stable ? :firebrick : :black, marker = e.stable ? :circle : :diamond,
                 strokewidth = 1.5, strokecolor = :white)
    end
    text!(ax1, T_plot[1]*1.3, 3e-6,
          text = L"f_i \approx %$(round(fi_star, sigdigits=2)),\;\; \mathrm{conv}=%$(round(conv,digits=3))",
          fontsize = 12, color = :black, align = (:left, :bottom))

    Legend(fig[1, 1],
        [LineElement(color = seg_color[:cold], linewidth = 2.8),
         LineElement(color = seg_color[:cie],  linewidth = 2.8),
         LineElement(color = seg_color[:cap],  linewidth = 2.8),
         LineElement(color = :gray55, linewidth = 1.6, linestyle = :dash),
         LineElement(color = fi_colors[2], linewidth = 1.0, linestyle = :dot),
         LineElement(color = :gray60, linewidth = 1.1),
         MarkerElement(marker=:circle, color=:firebrick, markersize=12, strokewidth=1.5, strokecolor=:white),
         MarkerElement(marker=:diamond, color=:black, markersize=12, strokewidth=1.5, strokecolor=:white)],
        [L"\Lambda\;\mathrm{Tab.3}\,(T<10^4)", L"\Lambda\;\mathrm{Tab.2\,CIE}", L"\Lambda\;\mathrm{cap}",
         L"\Lambda\;\mathrm{(PPL,\,old)}", L"\Lambda_{hd}\,f_i\,\mathrm{grid}", L"\dot{E}_{\mathrm{heat}}/(n_e n_H)",
         L"\mathrm{stable\,eq.}", L"\mathrm{unstable\,eq.}"],
        tellheight=false, tellwidth=false, halign=:left, valign=:top, margin=(8,8,8,8),
        framevisible=false, labelsize=11, rowgap=1, patchsize=(16,12), nbanks=1)

    ax2 = Axis(fig[2, 1],
        xlabel = L"T\;/\;T_0", ylabel = L"P_{\mathrm{eq}}\;/\;P_0",
        yscale = log10, xscale = log10,
        limits = (T_plot[1], T_plot[end], 1e-2, 8e0),
        xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        yminorticksvisible = true, yminorticks = IntervalsBetween(9),
        xticksize = 6, xminorticksize = 3, yticksize = 6, yminorticksize = 3,
        xtickalign = 1, ytickalign = 1, xminortickalign = 1, yminortickalign = 1,
        xticksmirrored = true, yticksmirrored = true,
        xgridvisible = false, ygridvisible = false, spinewidth = 1.5,
    )
    band!(ax2, T_plot, P_eq, fill(10.0, length(T_plot)), color = (:steelblue, 0.25))
    band!(ax2, T_plot, fill(0.01, length(T_plot)), P_eq, color = (:darkorange, 0.25))
    lines!(ax2, T_plot, P_eq, color = :black, linewidth = 2.5)
    vlines!(ax2, [T_split/T0, T_hi/T0, T_hot/T0], color=(:gray70,0.7), linewidth=0.9, linestyle=:dashdot)
    text!(ax2, T_plot[2]*4, 0.8, text="cooling", fontsize=14, color=:steelblue, font=:italic)
    text!(ax2, T_plot[end]*0.04, 0.05, text="heating", fontsize=14, color=:darkorange, font=:italic)

    rowgap!(fig.layout, 5)
    if save_plot
        mkpath(plot_dir)
        out = joinpath(plot_dir, plot_name)
        save(out, fig, pt_per_unit = 1)
        println("  Plot saved: $(out)")
    end
    display(fig)

    # Diagnostics
    Myr = 3.156e13
    # dedt_heat and t_cool MUST use the n_e n_H cooling RATE (= NE_NH_PER_NTOT2·n0²·Λ, the rate the
    # Townsend solver applies), NOT a raw n0²·Λ. NE_NH_PER_NTOT2 = μ²/(μ_e μ_h) ≈ 0.2267 is the DENSITY
    # prefactor and is SEPARATE from the table's conv = 2X/(1+X) = 0.8235 (already baked into Lambda_T0).
    # Route through the single source of truth (parameters.jl) so `heat_frac` is honestly a fraction of
    # the TRUE cooling rate; a bare n0²·Λ would over-state dedt_heat and under-state t_cool by ~4.41×.
    Ė_heat = heat_frac * cooling_rate_cgs(n0, Lambda_T0)   # f × (n_e n_H Λ)(T0,n0)  [erg cm⁻³ s⁻¹]
    t_cool = cooling_time_cgs(n0, T0, Lambda_T0)           # (3/2) n_tot kB T0 / (n_e n_H Λ)  [s]
    cold_eq = filter(e -> e.T < T_hi && e.stable, equilibria)

    println()
    println("=" ^ 72)
    println("  Schure (full) cooling curve -- summary")
    println("=" ^ 72)
    @printf("  X = %.2f  =>  conv = 2X/(1+X) = %.5f  ((n_e/n_H)_FI = %.5f)\n", X, conv, (1+X)/(2X))
    @printf("  T0 = %.2e K, n0 = %.3f cm^-3\n", T0, n0)
    @printf("  Lambda(T0) = %.4e erg cm^3 s^-1  (was KIGS 1.41e-22)\n", Lambda_T0)
    println()
    @printf("  cold branch (T<%.0e K): Table 3 at f_i = %.4e (log10 = %.4f)\n", T_split, fi_star, logfi_star)
    @printf("     chosen for continuity with Table-2 CIE Lambda_hd(1e4)=%.3e\n", 10.0^logLhd_split_cie)
    @printf("  CIE branch  : Table 2 for %.0e <= T < T_hi\n", T_split)
    @printf("  hot cap     : Lambda_eq(T_hot)*(T/T_hot)^%.1f for T >= T_hi\n", alpha_hi)
    @printf("     T_hi = %.4e K (Schure<->cap handoff),  T_hot = %.2e K\n", T_hi, T_hot)
    println()
    println("  Equilibria vs uniform-heating parabola  Lambda_eq = f Lambda(T0) (T/T0)^2:")
    if isempty(equilibria); println("    (none in scanned range)"); end
    for e in equilibria
        @printf("    T = %.3e K   d lnLambda/d lnT = %6.2f  -> %s\n", e.T, e.slope, e.stable ? "STABLE" : "unstable")
    end
    println()
    if isempty(cold_eq)
        println("  NOTE (honest): no stable cold equilibrium under uniform heating -- the cold/warm")
        println("  phase forms by thermal instability and (in the runs) is sustained by targeted")
        println("  Ohmic/reconnection heating, not the uniform thermostat. The stable point is the")
        @printf("  engineered hot cap at T_hot = %.2e K (slope %.0f).\n", T_hot, alpha_hi)
    end
    println()
    @printf("  Cooling time t_cool(T0) = %.3f Myr\n", t_cool/Myr)
    @printf("  Heating rate dedt_heat  = f*(n_e n_H Λ)(T0) = %.6e erg cm^-3 s^-1 (f=%.2f)\n", Ė_heat, heat_frac)
    println()
    println("  For the athinput:")
    @printf("    cooling_table = /path/to/%s\n", basename(table_path))
    @printf("    dedt_heat_cgs = %.6e\n", Ė_heat)
    println("=" ^ 72)

    return (table_path=table_path, T0=T0, n0=n0, conv=conv, Lambda_T0=Lambda_T0,
            fi_star=fi_star, logfi_star=logfi_star, T_split=T_split, T_hi=T_hi, T_hot=T_hot,
            alpha_hi=alpha_hi, heat_frac=heat_frac, dedt_heat=Ė_heat,
            equilibria=equilibria, cold_equilibria=cold_eq)
end

# Run the table generator only when this file is executed directly.
if abspath(PROGRAM_FILE) == @__FILE__
    generate_schure_curve()
end
