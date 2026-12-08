# Compensated magnetic energy per unit wavenumber from native FFT shell caches.
include(joinpath(@__DIR__, "cache_io.jl"))
include(joinpath(@__DIR__, "spectrum_density.jl"))

"""Format a resolution and transport coefficient without nested LaTeX delimiters."""
function spectra_label(nx1::Integer, eta::Real; with_res::Bool = true)
    eta_body = strip(string(eta_label(eta)), '$')
    with_res || return L"%$(eta_body)"
    res = strip(string(res_label(nx1)), '$')
    return L"%$(res),\; %$(eta_body)"
end

"""Use the controlled 512³ scan. A transferred snapshot cache is sufficient; a
history-only run.h5 is not. Production requires all nine curves. Test mode
can fall back to the working run if no scan member has a usable spectrum."""
function spectra_runs_for(cfg)
    have_cache = [String(n) for n in SPECTRA_RUNS if has_snapshot_cache(n)]
    names = resolve_runs([n for n in SPECTRA_RUNS if !(String(n) in have_cache)];
                         production = cfg.production)
    names = [String(n) for n in SPECTRA_RUNS if String(n) in names || String(n) in have_cache]
    isempty(names) || return names
    @warn "magnetic_spectra: no member of SPECTRA_RUNS is available — falling back to " *
          "\"$(cfg.run)\" alone. That is NOT the η scan this figure exists to show."
    return [String(cfg.run)]
end

"""`(run, nx1, eta, t_eddy, kn, Mk)` per run, sorted by resolution and then by decreasing η."""
function spectra_series(names; production::Bool = false)
    series = NamedTuple[]
    for name in names
        fix = "julia --project=. -t auto production/reduce.jl --run $name"
        rc, s = try
            (run_cache(name), last_snapshot_cache(name))
        catch err
            production && rethrow()      # the cache reader's own message names the fix
            @warn "the magnetic-spectra figure: SKIPPING \"$name\" — no usable cache: " *
                  first(split(sprint(showerror, err), '\n')) * "\n    Reduce it: $fix"
            continue
        end
        if s.spectra === nothing
            production && error("PRODUCTION mode: cache for \"$name\" holds no spectra. $fix")
            @warn "the magnetic-spectra figure: SKIPPING \"$name\" — cached snapshot has no spectra group. " *
                  "Reduce it:\n    $fix"
            continue
        end
        density = compensated_shell_densities(s.spectra, rc.attr["Lx1"])
        kn, Mk = smooth_spectrum(density.kn, density.Mk)
        push!(series, (run    = String(name),
                       nx1    = Int(get(rc.attr, "nx1", 0)),
                       eta    = Float64(get(rc.attr, "eta_ohm", NaN)),
                       t_eddy = s.t_eddy,
                       kn     = kn,
                       Mk     = Mk))
    end
    sort!(series; by = s -> (s.nx1, -s.eta))
    return series
end

"""Report spectra that extend outside the selected plotting limits."""
function warn_if_clipped(series)
    for s in series
        k, M = finite_pairs(s.kn, s.Mk)
        isempty(M) && continue
        lo, hi = extrema(M)
        if lo < LIMITS.Mk[1] || hi > LIMITS.Mk[2]
            @warn "magnetic_spectra: $(s.run) spans k^{5/3}M(k) = $lo .. $hi, outside LIMITS.Mk = $(LIMITS.Mk)"
        end
        maximum(k) > LIMITS.kn[2] &&
            @warn "the magnetic-spectra figure: \"$(s.run)\" reaches kL/2π = $(round(maximum(k); digits = 1)), " *
                  "past LIMITS.kn = $(LIMITS.kn) — its Nyquist end is CLIPPED."
    end
    return nothing
end

"""Render the standalone 512³ diffusivity survey from snapshot caches."""
function make_magnetic_spectra(cfg)
    names  = spectra_runs_for(cfg)
    series = spectra_series(names; production = cfg.production)
    if isempty(series) && !cfg.production && !(String(cfg.run) in names)
        @warn "the magnetic-spectra figure: no member of SPECTRA_RUNS has a usable cached " *
              "snapshot — falling back to \"$(cfg.run)\" alone. That is NOT the η scan this " *
              "figure exists to show."
        series = spectra_series([String(cfg.run)]; production = false)
    end
    isempty(series) && error("the magnetic-spectra figure: no run has a cached spectrum. Reduce at least " *
                             "\"$(cfg.run)\" first (production/reduce.jl --run $(cfg.run)).")

    length(series) == 1 &&
        @warn "the magnetic-spectra figure is a PLACEHOLDER: only \"$(series[1].run)\" has a cached spectrum, " *
              "and the figure exists to compare the 512³ resistivity scan."

    extras = [s.run for s in series if !(s.run in SPECTRA_RUNS)]
    isempty(extras) ||
        @warn "the magnetic-spectra figure: $(join(extras, ", ")) is drawn but is NOT in SPECTRA_RUNS — it was " *
              "appended so the figure is never empty. It may differ from the intended series " *
              "in more than η (conduction, heating cutoff); check before this figure ships."

    @info "magnetic_spectra: " * join(["$(s.run) ($(s.nx1)³, η = $(s.eta), " *
                              "t/t_eddy = $(round(s.t_eddy; digits = 2)))" for s in series], "; ")
    warn_if_clipped(series)
    return render_magnetic_spectra(series, "magnetic_spectra"; reverse_legend=true)
end

"""Draw previously reduced spectra, returning handles in their original drawing order."""
function spectrum_lines!(ax, series, colors, channel; label_snapshot=false)
    show_resolution = label_snapshot || !allequal(s.nx1 for s in series)
    return map(series, colors) do s, color
        k, energy = finite_pairs(s.kn, getproperty(s, channel))
        label = spectra_label(s.nx1, s.eta; with_res=show_resolution)
        if label_snapshot
            body = strip(string(label), '$')
            label = L"%$(body),\; t/t_{\mathrm{eddy}}=%$(round(s.t_eddy; digits=2))"
        end
        lines!(ax, k, energy; color, linestyle=LS_DATA, label)
    end
end

magnetic_spectrum_lines!(ax, series, colors; label_snapshot=false) =
    spectrum_lines!(ax, series, colors, :Mk; label_snapshot)

"""Apply the coefficient colors, legend order, and resolution label of the appendix scan."""
function spectrum_scan_panel!(ax, scan, colors, channel)
    curves = reverse(spectrum_lines!(ax, scan, colors, channel))
    axislegend(ax, curves, [c.label[] for c in curves]; position=(0.23, 0.015))
    annot!(ax, (0.035, 0.965), res_label(first(scan).nx1))
end

"""Magnify the same final 512³ shell in each appendix spectrum panel."""
function spectrum_tail_inset!(fig, ax, scan, colors, channel; ylimits, yticks, yminorticks)
    klo, khi = 298.0, 348.0
    ylo, yhi = ylimits
    lines!(ax, [klo, khi, khi, klo, klo], [ylo, ylo, yhi, yhi, ylo];
           SPECTRA_TAIL_BOUNDARY_STYLE...)

    box = ax.scene.viewport[]
    x, y = box.origin
    w, h = box.widths
    inset = Axis(fig; bbox=BBox(x + 0.831w, x + 0.978w, y + 0.27h, y + 0.947h),
                 xscale=log10, yscale=log10, xticks=([300, 330], ["300", "330"]),
                 yticks,
                 xticklabelsize=FS_MIN, yticklabelsize=FS_MIN,
                 xticklabelpad=2, yticklabelpad=2, xticksize=2.5, yticksize=2.5,
                 spinewidth=0.8, xtickwidth=0.8, ytickwidth=0.8,
                 xticksmirrored=false, yticksmirrored=false,
                 xminorticks=[310, 320, 340], yminorticks,
                 xminorticksize=1.5, yminorticksize=1.5)
    for (s, color) in zip(scan, colors)
        energy = getproperty(s, channel)
        lines!(inset, s.kn, energy; color, linestyle=LS_DATA, linewidth=LW_REF)
        scatter!(inset, [last(s.kn)], [last(energy)]; color, SPECTRA_TAIL_MARKER_STYLE...)
    end
    limits!(inset, klo, khi, ylo, yhi)
    return inset
end

"""Draw measured spectra with the Appendix A axes, line styles and page geometry."""
function render_magnetic_spectra(series, name; kn_limits=LIMITS.kn, mk_limits=LIMITS.Mk,
                                 label_snapshot=false, fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR,
                                 colors=nothing, legend_style=SPECTRA_LEGEND_STYLE,
                                 reverse_legend=false)
    with_theme(APJ_THEME) do
        pw = COL_W - 44
        ph = 0.68 * pw
        fig = apj_figure(:single; height = ph + 34)     # + x tick labels, x label, padding
        gl  = fig[1, 1] = GridLayout()

        ax = Axis(gl[1, 1]; width = pw, height = ph,
                  xlabel = LBL.k, ylabel = LBL.Mk, loglog()...)

        cols = if !isnothing(colors)
            colors
        elseif label_snapshot
            [HIGH_RES_SPECTRA_COLORS[s.nx1] for s in series]
        else
            series_colors(length(series))
        end
        curves = magnetic_spectrum_lines!(ax, series, cols; label_snapshot)

        xlims!(ax, kn_limits...)
        ylims!(ax, mk_limits...)
        reverse_legend && reverse!(curves)
        axislegend(ax, curves, [curve.label[] for curve in curves]; legend_style...)

        fit_width!(fig, [ax], COL_W)
        emit(fig, name; fig_dir, preview_dir)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    make_magnetic_spectra(cfg)
end
