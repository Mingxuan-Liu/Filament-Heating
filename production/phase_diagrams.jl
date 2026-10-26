# Heating/cooling distributions and the optional joint-heating correlation.
# Both phase panels share logarithmic bins and whole-cell normalization.
# Conditional means come from the full profile cache, not clipped histogram bins.

include(joinpath(@__DIR__, "cache_io.jl"))
import Contour

"""Reconstruct bin edges in log space; linear midpoint edges misplace logarithmic bins."""
function _phase_log_edges(centres::AbstractVector)
    lc = log10.(Float64.(centres))
    length(lc) >= 2 || error("_phase_log_edges: need at least two bin centres.")
    d = lc[2] - lc[1]
    return 10.0 .^ vcat(lc .- d / 2, lc[end] + d / 2)
end

"""Make empty bins transparent while retaining positive histogram counts."""
_phase_masked(H) = map(v -> v > 0 ? Float64(v) : NaN, Float64.(H))

"""Use the Ohmic histogram sum plus its clipped count as the shared cell denominator."""
function _cell_total(s)
    ch  = first(PHASE_CHANNELS)
    tot = sum(Float64.(getfield(s.phase, ch.key))) + Float64(get(s.attr, ch.clip, 0.0))
    tot > 0 || error("make_phase_diagrams: the phase grid holds no cells.")
    return tot
end

"""Cache keys and labels for the Ohmic and viscous phase panels."""
const PHASE_CHANNELS = [
    (key = :H_ohm,  clip = "phase_n_clipped_ohm",  mean = :frac_ohm,
     ylabel = LBL.ohmR,  tag = "Ohmic"),
    (key = :H_visc, clip = "phase_n_clipped_visc", mean = :frac_visc,
     ylabel = LBL.viscR, tag = "viscous"),
]

"""Report cells outside the reduction window and cells outside the narrower display.
Both fractions use the histogram sum plus clipped count. Nonpositive inputs cannot
enter a logarithmic histogram and are excluded by its kernel."""
function _report_clipping(s, ch)
    H      = Float64.(getfield(s.phase, ch.key))
    n_in   = sum(H)
    n_clip = Float64(get(s.attr, ch.clip, NaN))
    n_tot  = n_in + n_clip

    ratio = Float64.(s.phase.ratio)
    ix = findall(t -> LIMITS.T[1]      <= t <= LIMITS.T[2],      Float64.(s.phase.T))
    iy = findall(r -> LIMITS.pratio[1] <= r <= LIMITS.pratio[2], ratio)
    n_panel = sum(H[ix, iy])
    n_below = sum(H[:, findall(<(LIMITS.pratio[1]), ratio)])

    @printf("  %-9s clipped %.0f (%.2f %%); off panel %.2f %%; below y_lo %.2f %% (both of all cells)\n",
            ch.tag * ":", n_clip, 100 * n_clip / n_tot,
            100 * (1 - n_panel / n_tot), 100 * n_below / n_tot)
    return (n_clip, n_clip / n_tot, 1 - n_panel / n_tot)
end

"""Render latest-state heating/cooling histograms with one shared normalization."""
function make_phase_diagrams(run_name::AbstractString)
    s = last(production_series(run_name))
    s.phase === nothing &&
        error("make_phase_diagrams: $(basename(s.path)) holds no phase grids — " *
              "reduce it with kinds including :phase.")

    xe = _phase_log_edges(s.phase.T)          # cell EDGES, reconstructed in log space
    ye = _phase_log_edges(s.phase.ratio)

    println("the phase diagrams  cells the phase diagram does not show:")
    foreach(ch -> _report_clipping(s, ch), PHASE_CHANNELS)

    # Use the same whole-cell denominator for both channels.
    ncells = _cell_total(s)
    for ch in PHASE_CHANNELS
        pk = maximum(Float64.(getfield(s.phase, ch.key))) / ncells
        @info @sprintf("the phase diagrams: %s peak bin holds %.3g of all cells (bar top %.3g)",
                       ch.tag, pk, CRANGE.cellfrac[2])
        pk > CRANGE.cellfrac[2] &&
            @warn "the phase diagrams: $(ch.tag) peak is ABOVE the colourbar — the dense " *
                  "core renders flat. Raise CRANGE.cellfrac in apj_style.jl."
    end

    with_theme(APJ_THEME) do
        pw = COL_W - 46
        fig = apj_figure(:single; height = 2 * pw + 78)
        gl  = fig[1, 1] = GridLayout()
        pgl = gl[2, 1]  = GridLayout()        # the two panels; row 1 of gl is the colorbar

        axs = stack_axes!(pgl, length(PHASE_CHANNELS);
                          panel_h = pw, xlabel = LBL.T,
                          ylabels = [ch.ylabel for ch in PHASE_CHANNELS],
                          axis = merge(loglog(), DENSITY_AXIS_STYLE, (width = pw,)))

        hms = map(zip(axs, PHASE_CHANNELS)) do (ax, ch)
            H = getfield(s.phase, ch.key)
            hm = heatmap!(ax, xe, ye, _phase_masked(H) ./ ncells;
                          colormap = CMAP.cellfrac, colorrange = CRANGE.cellfrac,
                          colorscale = log10, nan_color = :transparent)

            refline_h!(ax, 1.0; color = C_DENSITY_REF)

            # Draw conditional means above the histogram.
            pm = prof(s, :volume, ch.mean)
            mx, my = finite_pairs(pm.T, pm.v)
            halo_line!(ax, mx, my; color = C_DENSITY_MEAN, halo = C_DENSITY_BG)

            xlims!(ax, LIMITS.T...)
            ylims!(ax, LIMITS.pratio...)
            ax.yticks = decade_ticks(LIMITS.pratio)
            return hm
        end

        Colorbar(gl[1, 1], hms[1]; vertical = false, flipaxis = true, label = LBL.cellfrac,
                 ticks = decade_ticks(CRANGE.cellfrac; pad = 0.0),
                 minorticks = IntervalsBetween(9))

        panel_tag!(axs[1], "(a)"; boxed = true)
        panel_tag!(axs[2], "(b)"; boxed = true)

        align_ylabels!(axs)
        rowgap!(gl, ROW_GAP)
        fit_width!(fig, axs, COL_W)
        let bw = Float64(axs[1].width[]), bh = Float64(axs[1].height[])
            @info "phase_diagrams: panel box $(round(bw; digits = 1)) × $(round(bh; digits = 1)) pt " *
                  "(aspect h/w = $(round(bh / bw; digits = 4)))"
            isapprox(bw, bh; rtol = 1e-3) ||
                @warn "phase_diagrams: panels are NOT square — §2 requires aspect 1 here."
        end
        @info "phase_diagrams: the white curve on each panel is the VOLUME-weighted " *
              "conditional mean of that panel's own y quantity — the same curve the " *
              "heating/cooling figures draw. On a uniform mesh volume weighting is " *
              "one-cell-one-vote, so it is the mean OF the plotted cloud rather than a " *
              "separate calculation. Say so in the caption."
        emit(fig, "phase_diagrams")
    end
end

"""Publish the fit/population diagnostics separately from the uncluttered figure."""
function write_heating_correlation_report(c, contours, core)
    mkpath(FIG_DIR)
    path = joinpath(FIG_DIR, "heating_correlation.txt")
    a = c.attr
    open(path,"w") do io
        println(io, "Run: ",a["run"],"; snapshot: ",a["source_snapshot"])
        println(io, "Time: code=",a["t_code"],"; t/t_eddy=",a["t_eddy"])
        println(io, "Input SHA256: ",a["athinput_sha256"])
        println(io, "Rates: saved in-situ ohmic_heating and viscous_heating, erg cm^-3 s^-1")
        println(io, "Background: cell counts per log-log bin / all mesh cells (uniform-grid volume weighting).")
        println(io, "Cold selection: ",a["T_lo_K"]," <= T[K] <= ",a["T_hi_K"])
        println(io, "Displayed fit: unbinned equal-cell-weight OLS within the densest 1-sigma cold-cell bins.")
        println(io, "Core selection: H_cold >= ",first(contours.levels),"; enclosed fraction = ",first(contours.enclosed))
        println(io, "Core selection is fixed at histogram-bin resolution, not tuned for fit quality.")
        println(io, "log10(Phi_visc) = intercept + slope*log10(eta J^2)")
        for k in ("n_cells","n_positive","n_cold","clipped_all","clipped_cold")
            println(io,k," = ",a[k])
        end
        for k in (:n,:slope,:intercept,:r2,:rms_dex,:xmin,:xmax)
            println(io,"core_fit_",k," = ",getfield(core,k))
        end
        println(io,"Full-cold comparison (not plotted): ",a["fit_method"])
        for k in ("fit_slope","fit_intercept","fit_r2","fit_rms_dex")
            println(io,"full_cold_",k," = ",a[k])
        end
        println(io,"R^2 and scatter are descriptive in log space; correlated simulation cells are not independent measurements.")
        println(io,"Contours are highest-density enclosed cold-cell probability, not fit confidence intervals or Gaussian-radius ellipses.")
        for i in eachindex(contours.levels)
            println(io,i," sigma: target=",COLD_ENCLOSED_PROBABILITIES[i],
                    ", threshold count=",contours.levels[i],", enclosed at bin resolution=",contours.enclosed[i])
        end
        println(io,"Only the 1-sigma contour is plotted (solid cyan). Counts are not smoothed.")
        println(io,"Standalone heating_correlation.jl uses 20/50/80% of a smoothed peak density, not enclosed-sigma contours, and fits full-box bin medians.")
        e=c.edges; centers=sqrt.(e[1:end-1].*e[2:end])
        ids=findall(x -> LIMITS.heating_joint[1] <= x <= LIMITS.heating_joint[2], centers)
        println(io,"Displayed range on each axis: ",LIMITS.heating_joint)
        println(io,"Cold-cell fraction outside displayed bin centers: ",1-sum(c.H_cold[ids,ids])/a["n_cold"])
        println(io,"Selected core cells are retained even when off-panel; no 1:1 or Pm scaling imposed.")
        println(io,"A fit within a density-selected core is a conditional description; its R^2 need not increase and is not evidence for a tighter full-population relation.")
        # Preserve separately computed ratio diagnostics on later renders.
        for name in ("heating_ratio_diagnostics.h5", "heating_ratio_bounds.h5")
            diagnostics = joinpath(run_cache_dir(a["run"]), name)
            isfile(diagnostics) || continue
            included = h5open(diagnostics, "r") do f
                matching = all(get(attrs(f), k, nothing) == a[k] for k in
                    ("run", "source_snapshot", "source_size", "source_mtime", "athinput_sha256"))
                matching && haskey(f,"report_text") || return false
                print(io,read(f,"report_text"))
                return true
            end
            included && break  # Prefer exact tests when both matching reports exist.
        end
    end
    return path
end

"""Joint dissipation density with cold-only enclosed-population contours and log-log fit."""
function make_heating_correlation(run_name::AbstractString)
    c = heating_correlation_cache(run_name)
    a = c.attr
    contours = cold_contour_levels(c.H_cold; total=a["n_cold"])
    core = heating_core_fit(c.H_cold,c.cold_moments; threshold=first(contours.levels))
    isfinite(core.slope) || error("Degenerate cold-core heating fit for $run_name")
    centers = sqrt.(c.edges[1:end-1].*c.edges[2:end])
    # Interpolate contours in the histogram’s log coordinates.
    lc = log10.(centers)
    slope_label, r2_label = round(core.slope;digits=2), round(core.r2;digits=2)
    fitlabel = L"m=%$slope_label,\quad R^2=%$r2_label"
    report = write_heating_correlation_report(c,contours,core)
    with_theme(APJ_THEME) do
        pw = COL_W - 48
        fig = apj_figure(:single; height=pw+90)
        gl = fig[1,1] = GridLayout()
        ax = Axis(gl[2,1]; loglog()..., DENSITY_AXIS_STYLE..., width=pw, height=pw,
                  xlabel=LBL.ohm_cgs, ylabel=LBL.visc_cgs)
        hm = heatmap!(ax,c.edges,c.edges,_phase_masked(c.H_all)./a["n_cells"];
                      colormap=CMAP.cellfrac,colorrange=CRANGE.cellfrac,
                      colorscale=log10,nan_color=:transparent)
        # Transform contour vertices back to cgs for the logarithmic plotting axes.
        paths = Contour.contours(lc,lc,Float64.(c.H_cold),[first(contours.levels)])
        for level in Contour.levels(paths), line in Contour.lines(level)
            xx,yy = Contour.coordinates(line)
            lines!(ax,10.0.^xx,10.0.^yy; color=C_DENSITY_CONTOUR,
                   linewidth=LW_THIN,linestyle=LS_COLD_CONTOUR)
        end
        lo=max(log10(LIMITS.heating_joint[1]),core.xmin)
        hi=min(log10(LIMITS.heating_joint[2]),core.xmax)
        xx=collect(range(lo,hi;length=128))
        yy=core.pivot_y .+ core.slope.*(xx.-core.pivot_x)
        lines!(ax,10.0.^xx,10.0.^yy; DENSITY_FIT_STYLE...)
        axislegend(ax,[LineElement(color=C_DENSITY_CONTOUR,linewidth=LW_THIN),
                       LineElement(; DENSITY_FIT_STYLE...)],
                      [L"\mathrm{H}\alpha:\ 1\sigma\ \mathrm{core}",fitlabel]; DENSITY_LEGEND_STYLE...)
        xlims!(ax,LIMITS.heating_joint...); ylims!(ax,LIMITS.heating_joint...)
        ax.xticks=decade_ticks(LIMITS.heating_joint; step=2)
        ax.yticks=decade_ticks(LIMITS.heating_joint; step=2)
        Colorbar(gl[1,1],hm;vertical=false,flipaxis=true,label=LBL.cellfrac,
                 ticks=decade_ticks(CRANGE.cellfrac;pad=0.),minorticks=IntervalsBetween(9))
        rowgap!(gl,ROW_GAP)
        fit_width!(fig,[ax],COL_W)
        @info "heating_correlation: cold-only fit/population diagnostics → $report"
        emit(fig,"heating_correlation")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    if isempty(cfg.figs) || "PHASE_DIAGRAMS" in cfg.figs
        make_phase_diagrams(cfg.run)
    end
    if isempty(cfg.figs) || "HEATING_CORRELATION" in cfg.figs
        make_heating_correlation(cfg.run)
    end
end
