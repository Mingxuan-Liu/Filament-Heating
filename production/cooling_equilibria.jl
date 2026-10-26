# Cooling function, cooling time at n0, and isobaric equilibria from the run cache.
# The heating normalization includes the historical applied-heating correction.

include(joinpath(@__DIR__, "cache_io.jl"))

# A slope above 5 separates the modified T^10 branch from the physical table.
const CAP_SLOPE_THRESHOLD = 5.0
# Refine crossings in log space, where each interpolated table segment is linear.
const EQ_GRID_POINTS = 4001
# Central-difference half-step for the local logarithmic cooling slope.
const EQ_SLOPE_DEX = 0.02

"""Applied uniform-heating amplitude divided by cooling at `(n0, T0)`.
Includes HEATING_APPLIED_FACTOR and the shared n_e n_H normalization."""
function heating_fraction(rc)
    Tt, Lt = Float64.(rc.cooling.T), Float64.(rc.cooling.Lambda)
    T0 = Float64(rc.attr["temp0_cgs"])
    n0 = Float64(rc.attr["n0_cgs"])
    Lambda_T0 = interp_cool_table(Tt, Lt, T0)
    return (f = HEATING_APPLIED_FACTOR * Float64(rc.attr["dedt_heat_cgs"]) / cooling_rate_cgs(n0, Lambda_T0),
            Lambda_T0 = Lambda_T0)
end

"""Find the beginning of the contiguous high-temperature branch with logarithmic
slope above `thresh`. Return NaN if absent. The transition lies within a table
segment, so the returned node can lie slightly below the exact breakpoint."""
function cap_onset(T::AbstractVector, Lambda::AbstractVector; thresh::Real = CAP_SLOPE_THRESHOLD)
    n = length(T)
    n >= 3 || return NaN
    slope(i) = (log10(Lambda[i + 1]) - log10(Lambda[i])) / (log10(T[i + 1]) - log10(T[i]))
    slope(n - 1) > thresh || return NaN            # hot end is not capped at all
    i = n - 1
    while i > 1 && slope(i - 1) > thresh
        i -= 1
    end
    return Float64(T[i])
end

"""Logarithmic cooling slope from a centered difference of the log-log interpolant.
Isobaric stability with constant volumetric heating compares this slope with 2."""
log_slope(Tt, Lt, T::Real; dex::Real = EQ_SLOPE_DEX) =
    (log10(interp_cool_table(Tt, Lt, T * 10.0^dex)) -
     log10(interp_cool_table(Tt, Lt, T * 10.0^-dex))) / (2 * dex)

"""Find sign changes of log(Lambda/Lambda_eq) and refine each crossing in log space.
Return the temperature, cooling coefficient, local slope, and stability flag."""
function find_equilibria(Tt, Lt, lam_eq; T_lo::Real, T_hi::Real, n::Integer = EQ_GRID_POINTS)
    T_hi > T_lo || return NamedTuple[]
    g = 10.0 .^ range(log10(T_lo), log10(T_hi); length = n)
    d = [log10(interp_cool_table(Tt, Lt, T)) - log10(lam_eq(T)) for T in g]

    roots = Float64[]
    for i in 1:(n - 1)
        (isfinite(d[i]) && isfinite(d[i + 1])) || continue
        if d[i] == 0
            push!(roots, g[i])
        elseif d[i] * d[i + 1] < 0
            w = d[i] / (d[i] - d[i + 1])                       # fraction of the log-T step
            push!(roots, 10.0^(log10(g[i]) + w * (log10(g[i + 1]) - log10(g[i]))))
        end
    end

    return map(roots) do r
        s = log_slope(Tt, Lt, r)                               # the stability criterion
        (T = r, Lambda = interp_cool_table(Tt, Lt, r), slope = s, stable = s > 2)
    end
end

"""Prescribed pressure ratios for the isobaric equilibrium-curve family."""
const P_FAMILY = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]

"""Pressure ratios labeled on the shared colorbar."""
const P_TICKS = [0.3, 0.5, 1.0, 2.0, 3.0]

"""Estimate the pressure span from conditional mean density times bin-center temperature.
This is a diagnostic approximation, not an exact pressure distribution."""
function pressure_span(run::AbstractString)
    p = prof(last(production_series(run)), :volume, :rho)
    vals = Float64[]
    for i in eachindex(p.T)
        (LIMITS.T[1] <= p.T[i] <= LIMITS.T[2]) || continue
        for v in (p.v[i], p.lo[i], p.hi[i])
            (isfinite(v) && v > 0) && push!(vals, v * p.T[i])
        end
    end
    isempty(vals) && return (NaN, NaN)
    sort!(vals)
    q(f) = vals[clamp(ceil(Int, f * length(vals)), 1, length(vals))]
    return (q(0.05), q(0.95))
end

"""Render the cached cooling table, isobaric equilibria, and cooling time at n0."""

function make_cooling_equilibria(run_name::AbstractString)
    rc = run_cache(run_name)
    Tt = Float64.(rc.cooling.T)
    Lt = Float64.(rc.cooling.Lambda)

    T0    = Float64(rc.attr["temp0_cgs"])
    n0    = Float64(rc.attr["n0_cgs"])
    gam   = Float64(rc.attr["gamma"])
    fcut  = Float64(rc.attr["heat_tcut_frac"])       # 0 ⇒ taper disabled (legacy runs)
    T_cut = fcut > 0 ? fcut * T0 : NaN               # Heating-taper midpoint.
    T_cap = cap_onset(Tt, Lt)                        # engineered Λ ∝ T^alpha_hi above this

    hf     = heating_fraction(rc)
    # At fixed pressure, Lambda_eq = f Lambda(T0) (T/T0)^2 (P0/P)^2.
    lam_eq_P(P) = T -> hf.f * hf.Lambda_T0 * (T / T0)^2 / P^2
    lam_eq      = lam_eq_P(1.0)
    # Use the same padded pressure range for curves and colorbar.
    P_lo, P_hi  = 10.0^(log10(minimum(P_FAMILY)) - 0.05), 10.0^(log10(maximum(P_FAMILY)) + 0.05)
    P_meas      = pressure_span(run_name)      # reported, not drawn

    # Evaluate cooling time at fixed n0 with the shared composition normalization.
    tcool_myr = cooling_time_cgs.(n0, Tt, Lt; gamma = gam) ./ SEC_PER_MYR

    # Search equilibria above the heating cutoff.
    eq_lo = isnan(T_cut) ? first(Tt) : max(T_cut, first(Tt))
    eqs   = find_equilibria(Tt, Lt, lam_eq; T_lo = eq_lo, T_hi = last(Tt))

    println("the cooling-equilibria figure  [$run_name]  table: $(get(rc.attr, "cool_table_path", "?"))")
    println(@sprintf("  T0 = %.3e K   n0 = %.3g cm^-3   Lambda(T0) = %.4e erg cm^3 s^-1",
                     T0, n0, hf.Lambda_T0))
    println(@sprintf("  dedt_heat_cgs = %.6e  =>  f = 1.5746 dedt_heat / (n_e n_H Lambda(T0)) [applied rate] = %.4f",
                     Float64(rc.attr["dedt_heat_cgs"]), hf.f))
    println(@sprintf("  equilibrium family drawn at P/P0 = %.3g … %.3g (%d curves, schure_curve.jl's fan)",
                     minimum(P_FAMILY), maximum(P_FAMILY), length(P_FAMILY)))
    println(@sprintf("  MEASURED conditional pressure, 5-95%% incl. the 2-sigma band: P/P0 = %.3g … %.3g",
                     P_meas[1], P_meas[2]))
    println(isnan(T_cut) ? "  heating taper DISABLED (heat_tcut_frac = 0)" :
            @sprintf("  heating cutoff: %.3g x T0 = %.3e K (Lambda_eq drawn above this only)",
                     fcut, T_cut))
    println(isnan(T_cap) ? "  no engineered high-T cap detected in the table" :
            @sprintf("  engineered cap onset (dlogL/dlogT > %.1f): T_hi = %.4e K", CAP_SLOPE_THRESHOLD, T_cap))
    if isempty(eqs)
        println("  NO equilibrium found above the cutoff — check f and the table.")
    end
    for e in eqs
        println(@sprintf("  equilibrium: T = %.4e K (%.3f T0)  Lambda = %.4e  dlogL/dlogT = %+.2f  => %s",
                         e.T, e.T / T0, e.Lambda, e.slope, e.stable ? "STABLE" : "unstable"))
    end
    flush(stdout)

    # Place annotations relative to fixed axis limits.
    xrel(T) = (log10(T) - log10(LIMITS.T_K[1])) /
              (log10(LIMITS.T_K[2]) - log10(LIMITS.T_K[1]))

    with_theme(APJ_THEME) do
        # Fixed panel boxes keep the page width independent of legend width.
        w_panel = COL_W - 46                     # ≈ what is left after the y ticks/label
        panel_h = 0.68 * w_panel
        fig = apj_figure(:single; height = 2 * panel_h + ROW_GAP + 40 + 3.2 * FS_LABEL)
        gl  = fig[1, 1] = GridLayout()
        axs = stack_axes!(gl, 2; panel_h = panel_h,
                          ylabels = [LBL.Lam, LBL.tcool], xlabel = LBL.T_K,
                          axis = loglog())
        foreach(ax -> ax.width = w_panel, axs)
        ax_lam, ax_tc = axs

        Colorbar(gl[0, 1]; colormap = CMAP.pressure, colorrange = (P_lo, P_hi),
                 scale = log10, vertical = false, flipaxis = true, label = LBL.Peq,
                 ticks = lin_ticks(P_TICKS), minorticks = logx().xminorticks)

        # The shaded high-temperature branch is a prescribed modification.
        for ax in axs
            isnan(T_cap) || vspan!(ax, T_cap, LIMITS.T_K[2]; color = C_BAND)
            isnan(T_cut) || refline_v!(ax, T_cut)
            refline_v!(ax, T0)
        end

        # Draw the equilibrium family before the measured cooling curve.
        eq_x = 10.0 .^ range(log10(isnan(T_cut) ? LIMITS.T_K[1] : T_cut),
                             log10(LIMITS.T_K[2]); length = 256)
        pgrad = cgrad(CMAP.pressure)
        prel(P) = (log10(P) - log10(P_lo)) / max(log10(P_hi) - log10(P_lo), eps())
        P0_color = pgrad[prel(1.0)]          # the fiducial member's own place on the ramp
        for P in P_FAMILY
            u = prel(P)
            fiducial = isapprox(P, 1.0)
            lines!(ax_lam, eq_x, lam_eq_P(P).(eq_x); color = pgrad[u],
                   linewidth = fiducial ? LW_CURVE : LW_REF)
        end
        lines!(ax_lam, finite_pairs(Tt, Lt)...; color = C_COOL, linestyle = LS_DATA)

        # Filled equilibrium markers denote stability; hollow markers denote instability.
        drawn = filter(e -> LIMITS.T_K[1] <= e.T <= LIMITS.T_K[2], eqs)
        length(drawn) == length(eqs) ||
            @warn "the cooling-equilibria figure: $(length(eqs) - length(drawn)) equilibrium/-a lie outside " *
                  "LIMITS.T_K = $(LIMITS.T_K) and are not drawn."
        for e in drawn
            if e.stable
                scatter!(ax_lam, [e.T], [e.Lambda]; color = OI.black, marker = :circle)
            else
                scatter!(ax_lam, [e.T], [e.Lambda]; color = :transparent, marker = :circle,
                         strokecolor = OI.black, strokewidth = LW_MARKER_STROKE)
            end
        end

        lines!(ax_tc, finite_pairs(Tt, tcool_myr)...; color = C_COOL, linestyle = LS_DATA)

        for ax in axs
            xlims!(ax, LIMITS.T_K...)
            ax.xticks = decade_ticks(LIMITS.T_K; pad = 0.25)
        end
        ylims!(ax_lam, LIMITS.Lam...)
        ax_lam.yticks = stacked_yticks(LIMITS.Lam; panel_h = panel_h)
        ylims!(ax_tc,  LIMITS.tcool...); ax_tc.yticks  = decade_ticks(LIMITS.tcool)

        isnan(T_cut) || annot!(ax_lam, (xrel(T_cut) - 0.012, 0.035), LBL.Tcut;
                               align = (:right, :bottom))
        annot!(ax_lam, (xrel(T0) + 0.012, 0.035), LBL.T0mark; align = (:left, :bottom))

        entries = [LineElement(color = P0_color, linewidth = LW_CURVE),
                   MarkerElement(color = OI.black, marker = :circle, markersize = MARKER_SZ),
                   MarkerElement(color = :transparent, marker = :circle, markersize = MARKER_SZ,
                                 strokecolor = OI.black, strokewidth = LW_MARKER_STROKE)]
        labels = [LBL.Lam_eq, "stable equilibrium", "unstable equilibrium"]
        axislegend(ax_lam, entries, labels; position = :lt)

        align_ylabels!(axs)
        rowgap!(gl, ROW_GAP)            # stack_axes! only set the gaps it knew about
        fit_width!(fig, axs, COL_W)
        emit(fig, "cooling_equilibria")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    make_cooling_equilibria(cfg.run)
end
