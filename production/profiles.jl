# Temperature-conditioned volume- and mass-weighted profiles.
# Evolution panels use selected snapshots; heating/cooling panels use the latest only.
# Dispersion bands describe cell scatter, not uncertainty of the mean.

include(joinpath(@__DIR__, "cache_io.jl"))     # → runs.jl → apj_style.jl → evolution.jl

const STACK_DECOR_W = 44.0
const STACK_DECOR_H = 54.0

"""Temperature PDF and conditional-profile rows, with shared labels and limits."""
const PROFILE_ROWS = [
    (kind = :profile, q = :pdf,  ylabel = LBL.pdf,  lims = LIMITS.pdf),
    (kind = :profile, q = :rho,  ylabel = LBL.rho,  lims = LIMITS.rho),
    (kind = :profile, q = :Ms,   ylabel = LBL.Ms,   lims = LIMITS.Ms),
    (kind = :profile, q = :vA,   ylabel = LBL.vA,   lims = LIMITS.vA),
    (kind = :profile, q = :beta, ylabel = LBL.beta, lims = LIMITS.beta),
]

"""Absolute-rate and local-ratio panel definitions for the selected weighting."""
heating_rows(method::Symbol) = [
    (kind = :rates,  q = :none,
     ylabel = method === :mass ? LBL.rateM : LBL.rateV, lims = LIMITS.rate),
    (kind = :ratios, q = :none,
     ylabel = method === :mass ? LBL.fracM : LBL.fracV, lims = LIMITS.ratio),
]

"""Find the outer cold/hot peaks of the latest volume-weighted temperature PDF.
Both volume- and mass-weighted figures use these same reference temperatures."""
function phase_peaks(run::AbstractString)
    s = last(production_series(run))
    pl = prof(s, :volume, :pdf)
    peaks, _ = _pdf_peaks(pl.T, pl.v)
    length(peaks) < 2 && (@warn "phase_peaks($run): the T-PDF is not bimodal — no phase markers"; return nothing)
    return (cold = Float64(pl.T[first(peaks)]), hot = Float64(pl.T[last(peaks)]))
end

"""Shade the inclusive Hα temperature selection, converting kelvin with the run’s T0.
This is a temperature selection, not an emissivity weight."""
function halpha_span!(ax, T0_cgs::Real; label::Bool = false)
    lo, hi = HALPHA_T_WINDOW_K ./ T0_cgs
    vspan!(ax, lo, hi; color = C_HALPHA)
    label && annot!(ax, (_xrel(sqrt(lo * hi)), 0.965), LBL.halpha;
                    align = (:center, :top), color = C_HALPHA_LABEL)
    return nothing
end

"""Draw final volume-PDF peak temperatures; optionally label them in kelvin."""
function phase_marks!(ax, pk, T0_cgs::Real; label::Bool = false, Tlims = LIMITS.T_profile)
    pk === nothing && return nothing
    for (T, c) in ((pk.cold, C_COLD), (pk.hot, C_HOT))
        refline_v!(ax, T; color = c)
        label || continue
        K = T * T0_cgs
        e = floor(Int, log10(K)); m = round(K / 10.0^e; digits = 1)
        # Attach peak labels to their reference lines and face them toward the panel interior.
        x = _xrel(T, Tlims)
        right = x < 0.5
        annot!(ax, (clamp(x + (right ? 0.03 : -0.03), 0.02, 0.98), 0.965),
               L"%$(m)\times 10^{%$(e)}\,\mathrm{K}";
               align = (right ? :left : :right, :top), color = c)
    end
    return nothing
end

"""Map data coordinates onto the fixed logarithmic axis range for annotation placement."""
_xrel(T, lims = LIMITS.T) = (log10(T) - log10(lims[1])) / (log10(lims[2]) - log10(lims[1]))
_yrel(y, lims) = (log10(y) - log10(lims[1])) / (log10(lims[2]) - log10(lims[1]))

"""Draw selected time profiles with the latest-state cell-dispersion band.
Temperature PDFs have no dispersion band."""
function draw_profile_panel!(ax, snaps, method::Symbol, q::Symbol, cols;
                             Tlims = LIMITS.T_profile)
    pl = prof(last(snaps), method, q)
    scatter_band!(ax, pl.T, pl.lo, pl.hi)
    q === :beta && refline_h!(ax, 1.0)      # β = 1: the equipartition line, beneath the data

    if q === :rho
        # Constant reference thermal pressure gives rho/rho0 = (T/T0)^(-1).
        Tr = collect(Tlims)
        lines!(ax, Tr, 1.0 ./ Tr; color = C_REF, linewidth = LW_REF, linestyle = LS_REF)
        T_anchor = 0.05
        annot!(ax, (_xrel(T_anchor, Tlims) + 0.015, _yrel(1 / T_anchor, LIMITS.rho) + 0.025),
               LBL.isobar; align = (:left, :bottom), color = C_REF)
    elseif q === :Ms
        hlines!(ax, [0.25]; color = C_REF, linewidth = LW_REF, linestyle = LS_REF)
        annot!(ax, (0.11, _yrel(0.25, LIMITS.Ms) + 0.025), LBL.Mtarget;
               align = (:left, :bottom), color = C_REF)
    end

    for (i, s) in enumerate(snaps)
        p    = prof(s, method, q)
        x, y = finite_pairs(p.T, p.v)       # empty temperature bins read as gaps, not zeros
        lines!(ax, x, y; color = cols[i], linestyle = LS_DATA)
    end
    return nothing
end

"""Draw the applied thermostat amplitude times its temperature taper.
Use a dense grid around the transition; this is a prescribed source, not a measured curve."""
function draw_uniform_heating!(ax, snap, method::Symbol, hp)
    isfinite(hp.dedt_heat_cgs) || return nothing        # run without a thermostat: nothing to draw
    # Resolve the narrow heating taper on a finer grid than the cached temperature bins.
    lo, hi = log10.(LIMITS.T)
    T = 10.0 .^ range(lo, hi; length = 512)
    if hp.tcut_frac > 0
        # Add samples within six transition widths of the cutoff.
        w  = hp.tcut_width
        fine = range(max(hp.tcut_frac - 6w, 10.0^lo), min(hp.tcut_frac + 6w, 10.0^hi); length = 256)
        T = sort!(unique!(vcat(T, collect(fine))))
    end
    g = heating_taper.(T, Ref(hp))
    # Stop drawing the taper below the visible rate range.
    keep = findall(>(1.0e-4), g)
    isempty(keep) && return nothing
    lines!(ax, Float64.(T[keep]), HEATING_APPLIED_FACTOR .* hp.dedt_heat_cgs .* g[keep];
           color = C_UNIFORM, linestyle = LS_UNIFORM, linewidth = LW_THIN,
           label = LBL.heat_u)
    return nothing
end

"""Draw latest-state conditional cooling, Ohmic, viscous, and total heating.
Both heating channels share bins and weights, so their means add exactly."""
function draw_rate_panel!(ax, snaps, method::Symbol, cols, hp, T0_cgs)
    s = last(snaps)
    po, pv = prof(s, method, :ohm), prof(s, method, :visc)
    halpha_span!(ax, T0_cgs; label = true)   # Draw shading before curves.

    draw_uniform_heating!(ax, s, method, hp)

    # The channels use identical bins and weights, so their conditional means add exactly.
    # Their dispersion bands do not add.
    for (lab, y, c) in ((LBL.cool, prof(s, method, :cool).v, C_COOL),
                        (nothing,  po.v,                     C_OHMIC),
                        (nothing,  pv.v,                     C_VISC),
                        (nothing,  po.v .+ pv.v,             C_TOTAL))
        xx, yy = finite_pairs(po.T, y)
        lines!(ax, xx, yy; color = c, linestyle = LS_DATA,
               label = lab === nothing ? nothing : lab)
    end
    axislegend(ax; position = :lb, nbanks = 1)
    return nothing
end

"""Draw latest-state arithmetic means of cell-level heating/cooling ratios.
The total band describes logarithmic cell scatter, not uncertainty of the mean."""
function draw_ratio_panel!(ax, snaps, method::Symbol, cols, T0_cgs)
    s  = last(snaps)
    pt = prof(s, method, :frac_tot)
    halpha_span!(ax, T0_cgs)                  # Draw shading before curves.
    scatter_band!(ax, pt.T, pt.lo, pt.hi)     # dispersion on the total, beneath the curves
    refline_h!(ax, 1.0)                       # heating = cooling: the whole question

    for (q, c, lab) in ((:frac_ohm,  C_OHMIC, LBL.q_eta),
                        (:frac_visc, C_VISC,  LBL.q_nu),
                        (:frac_tot,  C_TOTAL, LBL.q_tot))
        p    = prof(s, method, q)
        x, y = finite_pairs(p.T, p.v)
        lines!(ax, x, y; color = c, linestyle = LS_DATA, label = lab)
    end
    axislegend(ax; position = :lt, nbanks = 3)
    return nothing
end

"""Place the selected snapshot times below the conditional-profile stack."""
function time_legend!(gl, row::Integer, snaps, cols)
    Legend(gl[row, 1],
           [LineElement(color = cols[i], linewidth = LW_CURVE) for i in eachindex(snaps)],
           [t_label(s.t_eddy) for s in snaps];
           orientation = :horizontal, nbanks = 2, colgap = 8)
    return 1
end

"""Build temperature-conditioned panels for volume or mass weighting with shared styling."""
function make_profile_figure(run::AbstractString; method::Symbol, rows, name::AbstractString,
                             phase_lines::Bool = false)
    method in (:volume, :mass) ||
        error("make_profile_figure: method must be :volume or :mass, got :$method")
    snaps = production_series(run)
    isempty(snaps) && error("make_profile_figure: no cached snapshots for \"$run\".")
    Tlims = any(r -> r.kind === :profile, rows) ? LIMITS.T_profile : LIMITS.T
    if any(r -> r.kind === :profile, rows)
        # Exclude snapshots earlier than the current profile interval, including from old caches.
        early = count(s -> s.t_eddy < PROFILE_START_T_EDDY, snaps)
        snaps = filter(s -> s.t_eddy >= PROFILE_START_T_EDDY, snaps)
        isempty(snaps) && error("$name: no cached profiles at or after " *
                                "$PROFILE_START_T_EDDY eddy turnover times. Rerun the production reduction.")
        early > 0 && @warn "$name: excluded $early early cached snapshot(s). " *
            "Rerun the production reduction to select up to $N_SNAPSHOTS times from " *
            "$PROFILE_START_T_EDDY eddy turnover times through the latest output."
        @info "$name: profile times t/t_eddy = " * join([s.t_eddy for s in snaps], ", ")
    end
    cols = series_colors(length(snaps))
    hp   = cached_heat_params(run)   # Read cached thermostat metadata.
    pk     = phase_lines ? phase_peaks(run) : nothing
    T0_cgs = Float64(run_cache(run).attr["temp0_cgs"])
    pk === nothing || @info "$name: phase peaks — cold $(round(pk.cold * T0_cgs; sigdigits = 3)) K " *
                            "($(round(pk.cold; sigdigits = 3)) T₀), hot " *
                            "$(round(pk.hot * T0_cgs; sigdigits = 3)) K ($(round(pk.hot; sigdigits = 3)) T₀)"

    with_theme(APJ_THEME) do
        n = length(rows)
        w = COL_W - STACK_DECOR_W
        h = min(STACK_ASPECT * w, (MAX_H - STACK_DECOR_H - (n - 1) * ROW_GAP) / n)

        fig = apj_figure(:single; height = n * h + (n - 1) * ROW_GAP + STACK_DECOR_H)
        gl  = fig[1, 1] = GridLayout()
        axs = stack_axes!(gl, n; panel_h = h, ylabels = [r.ylabel for r in rows],
                          xlabel = LBL.T, axis = loglog())
        # Fit axis boxes to the column width without rescaling text.
        foreach(ax -> ax.width = w, axs)

        for (i, row) in enumerate(rows)
            ax = axs[i]
            phase_marks!(ax, pk, T0_cgs; label = i == 1, Tlims = Tlims)
            row.kind === :profile ? draw_profile_panel!(ax, snaps, method, row.q, cols; Tlims = Tlims) :
            row.kind === :rates   ? draw_rate_panel!(ax, snaps, method, cols, hp, T0_cgs) :
            row.kind === :ratios  ? draw_ratio_panel!(ax, snaps, method, cols, T0_cgs)    :
            error("make_profile_figure: unknown row kind :$(row.kind)")

            xlims!(ax, Tlims...)            # Fixed across snapshots.
            ylims!(ax, row.lims...)
            ax.yticks = stacked_yticks(row.lims; panel_h = h, pad = label_pad(row.q))
        end

        if any(r -> r.kind === :profile, rows) && length(snaps) > 1
            time_legend!(gl, n + 1, snaps, cols)
            rowgap!(gl, ROW_GAP)      # stack_axes! set the gaps before the legend row existed
        end

        align_ylabels!(axs)                  # after plotting AND after the limits are set
        fit_width!(fig, axs, COL_W)          # exact single-column width
        h_final = cap_height!(fig, axs)      # ≤ MAX_H, one page, width untouched

        # Recompute tick thinning after the final panel-height fit.
        for (i, row) in enumerate(rows)
            axs[i].yticks = stacked_yticks(row.lims; panel_h = h_final, pad = label_pad(row.q))
        end
        resize_to_layout!(fig)
        emit(fig, name)
    end
end

"""Render the PDF, density, Mach number, rms Alfvén speed, and beta at selected times."""
make_profiles(run::AbstractString; method::Symbol = :volume) =
    make_profile_figure(run; method = method, rows = PROFILE_ROWS, phase_lines = true,
                        name = method === :mass ? "profiles_mass" : "profiles_volume")

"""Render absolute rates and local heating/cooling ratios for the latest cached state."""
make_heating_cooling(run::AbstractString; method::Symbol = :volume) =
    make_profile_figure(run; method = method, rows = heating_rows(method),
                        name = method === :mass ? "heating_cooling_mass" : "heating_cooling_volume")

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    for (name, f) in (("profiles_volume",        () -> make_profiles(cfg.run; method = :volume)),
                      ("profiles_mass",          () -> make_profiles(cfg.run; method = :mass)),
                      ("heating_cooling_volume", () -> make_heating_cooling(cfg.run; method = :volume)),
                      ("heating_cooling_mass",   () -> make_heating_cooling(cfg.run; method = :mass)))
        (isempty(cfg.figs) || uppercase(name) in cfg.figs) && f()
    end
end
