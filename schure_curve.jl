# Construct the Schure cooling table used by the Townsend cooling solver.
# Schure Lambda_hd is normalized to n_H^2. Convert to the solver's fixed
# n_e n_H convention with Lambda_table = Lambda_hd * 2X/(1+X).
# The low-temperature electron fraction is chosen for continuity at 10^4 K.
# Above the cap intersection, use a T^alpha_hi branch with alpha_hi > 2
# for an isobarically stable hot equilibrium.
#
# Inputs: setups/schure_cie_table2.txt and setups/schure_dm72_lowT_table3.txt.
# Output: setups/cooling_tables/icm_schure_cooling.txt.
# Runtime production analysis uses each run's own cooling table.

using Printf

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

"""Write the Schure cooling table and report its equilibrium temperatures and normalization."""
function generate_schure_curve(;
    X           = 0.7,          # hydrogen mass fraction (matches cooling.hpp)
    T_hot       = 3.5e7,        # hot stable equilibrium [K] (~3 keV ICM)
    alpha_hi    = 10.0,         # cap slope (> 2 gives a stable hot equilibrium)
    heat_frac   = 0.4,          # fraction of the cooling rate at (T0, n0)
    T_split     = 1.0e4,        # Table 3 (below) <-> Table 2 CIE (above)
    fi_cold     = nothing,      # f_i for T < T_split; `nothing` => derive by continuity at T_split
    n_points    = 150,
    T_min       = 1.0e2,
    T_max       = 3.5e8,        # upper table temperature [K]
    table3_path = "./setups/schure_dm72_lowT_table3.txt",
    table2_path = "./setups/schure_cie_table2.txt",
    table_path  = "./setups/cooling_tables/icm_schure_cooling.txt",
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

    # _interp1 clamps to endpoints; require the requested grid to remain within the source tables.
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

    # Check continuity in the logarithmic quantity used to determine f_i.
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

    # Diagnostics
    Myr = 3.156e13
    # Both rates use n_e n_H, independently of the convention factor already in Lambda_T0.
    Ė_heat = heat_frac * cooling_rate_cgs(n0, Lambda_T0)   # f × (n_e n_H Λ)(T0,n0)  [erg cm⁻³ s⁻¹]
    t_cool = cooling_time_cgs(n0, T0, Lambda_T0)           # (3/2) n_tot kB T0 / (n_e n_H Λ)  [s]
    cold_eq = filter(e -> e.T < T_hi && e.stable, equilibria)

    println()
    println("=" ^ 72)
    println("  Schure (full) cooling curve -- summary")
    println("=" ^ 72)
    @printf("  X = %.2f  =>  conv = 2X/(1+X) = %.5f  ((n_e/n_H)_FI = %.5f)\n", X, conv, (1+X)/(2X))
    @printf("  T0 = %.2e K, n0 = %.3f cm^-3\n", T0, n0)
    @printf("  Lambda(T0) = %.4e erg cm^3 s^-1\n", Lambda_T0)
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
        @printf("  No stable equilibrium below the hot cap at T_hot = %.2e K.\n", T_hot)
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
