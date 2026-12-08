# Explicit dissipation and Hα-window heating fractions from paired time histories.
include(joinpath(@__DIR__, "cache_io.jl"))
include(joinpath(@__DIR__, "convergence_fraction_statistics.jl"))
using Printf

const CONV_CHANNELS = [
    (total = :visc, halpha = :visc_ha, label = LBL.dissV, tag = "viscous"),
    (total = :ohm,  halpha = :ohm_ha,  label = LBL.dissO, tag = "Ohmic"),
    (total = :tot,  halpha = :tot_ha,  label = LBL.dissT, tag = "viscous + Ohmic"),
]

const CONV_REGIONS = [
    (field = :total,  header = "Total box", short = "Total box"),
    (field = :halpha,
     header = L"\mathrm{H}\alpha\ \mathrm{window}\ (%$(Int(HALPHA_T_WINDOW_K[1]))\!-\!%$(Int(HALPHA_T_WINDOW_K[2]))\,\mathrm{K})",
     short  = L"\mathrm{H}\alpha\ \mathrm{window}"),
]

"""Coarsest run darkest, finest brightest. Colors and marker shapes are keyed by
resolution in apj_style.jl, so filtering a figure's run list cannot recolor the
remaining meshes. Marker shapes also distinguish the series in greyscale."""
function _series(runs)
    styles = [resolution_style(r.N) for r in runs]
    return ([s.color for s in styles], [s.marker for s in styles], [res_label(r.N) for r in runs])
end

"""One resolution's points with ±`DISS_ERR_NSIGMA`·σ bars, joined by a thin line of the same
colour. Non-finite or non-positive entries are dropped so a log panel never tries to draw
them. `positive_y = false` retains physical zero fractions on a linear y axis."""
function _plot_series!(ax, x, y; color, marker, sigma = nothing, ylo = nothing, positive_y = true,
                       restarted = falses(length(x)))
    keep = [i for i in eachindex(x, y) if isfinite(x[i]) && isfinite(y[i]) && x[i] > 0 &&
            (positive_y ? y[i] > 0 : y[i] >= 0)]
    isempty(keep) && return nothing
    xs, ys = Float64.(x[keep]), Float64.(y[keep])
    if sigma !== nothing
        e = DISS_ERR_NSIGMA .* Float64.(sigma[keep])
        floor_y = ylo === nothing ? 0.0 : Float64(ylo)
        elo = [min(e[i], max(ys[i] - floor_y, ys[i] * 1e-3)) for i in eachindex(ys)]
        errorbars!(ax, xs, ys, elo, e; color = color, linewidth = LW_MINOR, whiskerwidth = 4)
    end
    lines!(ax, xs, ys; color = color, linewidth = LW_THIN)
    for restart in (false, true)
        sel = findall(==(restart), restarted[keep])
        isempty(sel) && continue
        scatter!(ax, xs[sel], ys[sel]; conv_marker_style(color, restart)...,
                 marker = marker, markersize = MARKER_SZ)
    end
    return nothing
end

"""Plot the six heating-rate panels and the Hα-window fraction. Fraction markers
are ratios of time-averaged powers; their ±3σ bars are temporal scatter of
the instantaneous paired ratio. The horizontal line averages the six markers."""
function make_dissipation_convergence(; runs = CONVERGENCE_RUNS, slot::Symbol = CONV_SLOT,
                                        fraction_style = CONV_FRACTION_STYLE,
                                        name::AbstractString = "dissipation_convergence")
    slot in keys(CONV_LAYOUT) || error("make_dissipation_convergence: slot must be :single or :double")
    lay = getfield(CONV_LAYOUT, slot)
    cols, marks, labs = _series(runs)
    fractions = conv_window_high_eta(runs)
    fraction_stats = Dict{Tuple{Int,Int},NamedTuple}()
    for p in fractions
        run = only(filter(r -> r.N == p.N, runs))
        run_name = conv_fraction_run_name(p)
        isfile(run_cache_path(run_name)) || error(
            "Missing paired history cache for $run_name. Transfer its run.h5 or use " *
            "production/reduce.jl's reduce_history(\"$run_name\"); no snapshots are needed.")
        rc = run_cache(run_name)
        fraction_stats[(p.N, p.index)] = cached_conv_fraction_statistics(run, p; rc = rc)
    end
    fake = String[]                       # series whose error bars are the stand-in
    nrow, ncol = length(CONV_CHANNELS), length(CONV_REGIONS)

    with_theme(APJ_THEME) do
        pw = (lay.width - lay.decor_w) / ncol
        ph = lay.aspect * pw
        fig = apj_figure(slot; height = (nrow + 1) * ph + 92)
        gl  = fig[1, 1] = GridLayout()

        axs = Matrix{Axis}(undef, nrow, ncol)
        for (r, ch) in enumerate(CONV_CHANNELS), (c, rg) in enumerate(CONV_REGIONS)
            ax = Axis(gl[r + 1, c]; width = pw, height = ph,
                      xlabel = r == nrow ? LBL.eta : "",
                      ylabel = c == 1 ? ch.label : "",
                      loglog()...)
            axs[r, c] = ax
            refline_h!(ax, 1.0)                       # Q = Ėinj: a reference, not a ceiling
            for (k, run) in enumerate(runs)
                fld = getfield(ch, rg.field)
                sd, real = conv_sigma(run, fld)
                real || push!(fake, "$(run.N)³ $(fld)")
                _plot_series!(ax, run.eta, getfield(run, fld);
                              color = cols[k], marker = marks[k], sigma = sd,
                              ylo = LIMITS.diss_conv[1], restarted = conv_restarted(run))
            end
            xlims!(ax, LIMITS.eta...)
            ylims!(ax, LIMITS.diss_conv...)
            ax.xticks = decade_ticks(LIMITS.eta;  pad = 0.15)
            ax.yticks = decade_ticks(LIMITS.diss_conv; pad = 0.30)
        end

        for r in 1:nrow
            linkyaxes!(axs[r, :]...)
            for c in 2:ncol
                hideydecorations!(axs[r, c]; ticks = false, minorticks = false, grid = false)
            end
        end
        for c in 1:ncol
            linkxaxes!(axs[:, c]...)
            for r in 1:(nrow - 1)
                hidexdecorations!(axs[r, c]; ticks = false, minorticks = false, grid = false)
            end
        end

        for (c, rg) in enumerate(CONV_REGIONS)
            Label(gl[1, c], getfield(rg, lay.header); fontsize = FS_TEXT, halign = :center,
                  padding = (0, 0, 2, 0))
        end

        chi_ax = Axis(gl[nrow + 2, 1:ncol]; width = pw, height = ph, halign = :center,
                      xlabel = LBL.eta, ylabel = LBL.chi_ha, logx()...,
                      yticks = lin_ticks(fraction_style.ticks),
                      yminorticks = fraction_style.minor_ticks)
        refline_h!(chi_ax, mean(p.chi for p in fractions))
        for p in fractions
            style = resolution_style(p.N)
            e = DISS_ERR_NSIGMA * fraction_stats[(p.N, p.index)].sigma_instantaneous
            fraction_style.limits[1] <= p.chi - e <= p.chi + e <= fraction_style.limits[2] ||
                error("N=$(p.N) χ scatter extends outside the selected y limits; use a wider fraction_style.")
            errorbars!(chi_ax, [p.eta], [p.chi], [e]; color = style.color,
                       linewidth = LW_MINOR, whiskerwidth = 4)
            scatter!(chi_ax, [p.eta], [p.chi]; conv_marker_style(style.color, p.restarted)...,
                     marker = style.marker, markersize = MARKER_SZ)
        end
        xlims!(chi_ax, LIMITS.eta...); ylims!(chi_ax, fraction_style.limits...)
        chi_ax.xticks = decade_ticks(LIMITS.eta; pad = 0.15)
        linkxaxes!(axs[:, 1]..., chi_ax)
        annot!(chi_ax, fraction_style.label_position, L"\eta\gtrsim5\eta_{\mathrm{ref}}";
               align = fraction_style.label_align)

        elems = [[LineElement(color = cols[k], linewidth = LW_THIN),
                  MarkerElement(; conv_marker_style(cols[k], all(conv_restarted(runs[k])))...,
                                marker = marks[k], markersize = MARKER_SZ)]
                 for k in eachindex(runs)]
        Legend(gl[nrow + 3, 1:ncol], elems, labs;
               orientation = :horizontal, nbanks = 1, colgap = slot === :single ? 6 : 10)

        align_ylabels!(vcat(vec(axs), [chi_ax]))
        colgap!(gl, COL_GAP); rowgap!(gl, ROW_GAP)
        rowgap!(gl, nrow + 1, fraction_style.top_gap)
        fit_width!(fig, vcat(vec(axs), [chi_ax]), lay.width)
        isempty(fake) ||
            @warn "dissipation_convergence: error bars are PLACEHOLDERS " *
                  "($(round(Int, 100 * PLACEHOLDER_REL_SIGMA)) % of each value, drawn at " *
                  "±$(DISS_ERR_NSIGMA)σ) for: $(join(unique(fake), ", ")). " *
                  "Export that run's dissipation table — see CONVERGENCE_RUNS."
        emit(fig, name)
    end
end

const NUMERICS_ANCHOR = (N = 256, eta = 1.0e-3)

const NUMERICS_EXPONENT = 4 / 3

const ETA_NUM_ESTIMATES = [(N = 128, eta = 3.0e-4), (N = 256, eta = 1.0e-4)]

const RUN_SNAP_DEX = 0.03

eta_scaled(eta0::Real, N0::Real, N) = @. eta0 * (N0 / N)^NUMERICS_EXPONENT

"""The five measured 128³–2048³ points near 5η_ref, with χ formed from the same
time-averaged powers used in the third row. The target uses the paper's existing
reference scaling. Require exactly one actual run within `RUN_SNAP_DEX` for each
resolution; do not interpolate or fall back to its largest resistivity."""
function conv_window_sequence(runs = CONVERGENCE_RUNS)
    return map((128, 256, 512, 1024, 2048)) do N
        matches = findall(r -> r.N == N, runs)
        length(matches) == 1 || error("Expected exactly one convergence series for N=$N")
        run = runs[only(matches)]
        eta_target = eta_scaled(5 * NUMERICS_ANCHOR.eta, NUMERICS_ANCHOR.N, N)
        candidates = findall(e -> isfinite(e) && e > 0 &&
                                 abs(log10(e / eta_target)) <= RUN_SNAP_DEX, run.eta)
        length(candidates) == 1 ||
            error("Expected exactly one measured N=$N run near 5η_ref=$eta_target")
        i = only(candidates)
        return (N = N, index = i, eta_target = eta_target, eta = Float64(run.eta[i]),
                chi = conv_window_fraction(run)[i], restarted = conv_restarted(run)[i])
    end
end

"""Every measured point at or above each resolution's sampled ~5η_ref member.
Use the same 0.03-dex reference matching as the paper's sequence, so the rounded
2048³ coefficient (3e-4 versus an analytic target 3.125e-4) remains included.
This is a coefficient-based selection, independent of the measured heating."""
function conv_window_high_eta(runs = CONVERGENCE_RUNS)
    points = NamedTuple[]
    for anchor in conv_window_sequence(runs)
        run = only(filter(r -> r.N == anchor.N, runs))
        fractions = conv_window_fraction(run)
        restart = conv_restarted(run)
        selected = findall(e -> isfinite(e) && e >= anchor.eta, run.eta)
        for i in sort(selected; by = i -> run.eta[i])
            push!(points, (N = run.N, index = i, eta_target = anchor.eta_target,
                           eta = Float64(run.eta[i]), chi = fractions[i],
                           restarted = restart[i]))
        end
    end
    return points
end

"""The η_num ∝ N^{-4/3} track through the per-resolution estimates, with the slope FIXED at
`NUMERICS_EXPONENT` and only the prefactor fitted (least squares in log space, i.e. the
log-mean). A line of the theoretical slope cannot pass exactly through two independent
estimates, so neither lies on it; `resid_dex` says by how much, and `p_two_point` is the
slope the two estimates would imply on their own — reported, not drawn."""
function eta_num_fit(est = ETA_NUM_ESTIMATES)
    p    = NUMERICS_EXPONENT
    logA = sum(log10(e.eta) + p * log10(e.N) for e in est) / length(est)
    resid = [log10(e.eta) - (logA - p * log10(e.N)) for e in est]
    p2 = length(est) == 2 ?
        -(log10(est[2].eta) - log10(est[1].eta)) / (log10(est[2].N) - log10(est[1].N)) : NaN
    return (A = 10.0^logA, resid_dex = resid, p_two_point = p2)
end

"""That resolution's Q_tot/Ėinj (and its 1σ) at resistivity `eta`."""
function tot_at(run, eta::Real)
    x, y = Float64.(run.eta), Float64.(run.tot)
    sd, _ = conv_sigma(run, :tot)
    d = abs.(log10.(x) .- log10(eta))
    k = argmin(d)
    restart = conv_restarted(run)
    d[k] <= RUN_SNAP_DEX && return (tot = y[k], sd = sd[k], eta_used = x[k], mode = :run,
                                   restarted = restart[k])
    p = sortperm(x); x, y, s = x[p], y[p], Float64.(sd)[p]
    (first(x) <= eta <= last(x)) ||
        return (tot = NaN, sd = NaN, eta_used = Float64(eta), mode = :missing, restarted = false)
    j = searchsortedfirst(x, eta)
    f = (log10(eta) - log10(x[j - 1])) / (log10(x[j]) - log10(x[j - 1]))
    li(v) = 10.0^(log10(v[j - 1]) + f * (log10(v[j]) - log10(v[j - 1])))
    return (tot = li(y), sd = li(s), eta_used = Float64(eta), mode = :interp,
            restarted = any(restart[p][j-1:j]))
end

"""Resolutions with a measured or interpolable point near the fixed equivalence track.
The lone 2048³ η=3e-4 measurement is far from its predicted η=6.25e-5, so
it is omitted from BOTH panels, including the faint scan points and axis ticks."""
function numerical_dissipation_runs(runs = CONVERGENCE_RUNS)
    return [r for r in runs if tot_at(r, eta_scaled(NUMERICS_ANCHOR.eta,
                    NUMERICS_ANCHOR.N, r.N)).mode !== :missing]
end

"""Plot the reference coefficient scaling and the explicit heating at that scaling."""
function make_numerical_dissipation(; runs = numerical_dissipation_runs())
    cols, marks, _ = _series(runs)
    N0, e0 = NUMERICS_ANCHOR.N, NUMERICS_ANCHOR.eta
    fitn   = eta_num_fit()

    pred = map(enumerate(runs)) do (k, run)
        ep = eta_scaled(e0, N0, run.N)
        t  = tot_at(run, ep)
        (N = run.N, eta_pred = ep, k = k, t...)
    end

    println("numerical_dissipation  anchor: eta = $(e0) at $(N0)^3   scaling eta ~ (dx/L)^4/3")
    for p in pred
        v = p.mode === :missing ? "      —" : @sprintf("%.4f", p.tot)
        println(@sprintf("  %4d^3  predicted eta = %.3e  used %.3e  [%-7s]  Q_tot/Edot_inj = ", p.N,
                         p.eta_pred, p.eta_used, string(p.mode)), v)
    end
    println(@sprintf("  eta_num track (slope fixed at 4/3): v_A,L * L = A = %.3e (code units)", fitn.A))
    for (e, r) in zip(ETA_NUM_ESTIMATES, fitn.resid_dex)
        println(@sprintf("    estimate %4d^3  eta_num = %.1e   off the track by %+.3f dex", e.N, e.eta, r))
    end
    println(@sprintf("    the two estimates alone would imply a slope of %.2f (drawn: %.2f)",
                     fitn.p_two_point, NUMERICS_EXPONENT))
    missing_N = [p.N for p in pred if p.mode === :missing]
    isempty(missing_N) ||
        @info "numerical_dissipation: no run at the equivalent η yet for " *
              join(["$(n)³" for n in missing_N], ", ") *
              " — its predicted η is marked (×) on the upper panel; the lower panel has no point for it."
    flush(stdout)

    with_theme(APJ_THEME) do
        pw = COL_W - 46
        ph = 0.62 * pw
        fig = apj_figure(:single; height = 2 * ph + ROW_GAP + 60)
        gl  = fig[1, 1] = GridLayout()
        axs = stack_axes!(gl, 2; panel_h = ph, xlabel = LBL.N,
                          ylabels = [LBL.eta, LBL.dissT], axis = merge(loglog(), (width = pw,)))
        ax_eta, ax_q = axs

        Ngrid = 10.0 .^ range(log10(LIMITS.res[1]), log10(LIMITS.res[2]); length = 128)

        refcurve!(ax_eta, Ngrid, fitn.A .* Ngrid .^ (-NUMERICS_EXPONENT))
        scatter!(ax_eta, Float64[e.N for e in ETA_NUM_ESTIMATES], Float64[e.eta for e in ETA_NUM_ESTIMATES];
                 color = :transparent, marker = :star5, markersize = MARKER_SZ + 2,
                 strokecolor = C_REF, strokewidth = LW_MARKER_STROKE)
        annot!(ax_eta, (0.03, 0.06), LBL.eta_num; align = (:left, :bottom), color = C_REF)

        lines!(ax_eta, Ngrid, eta_scaled(e0, N0, Ngrid); color = C_TOTAL, linewidth = LW_THIN)
        for (k, run) in enumerate(runs)
            for restart in (false, true)
                sel = findall(==(restart), conv_restarted(run))
                isempty(sel) && continue
                scatter!(ax_eta, fill(Float64(run.N), length(sel)), Float64.(run.eta[sel]);
                         conv_marker_style((cols[k], 0.45), restart)...,
                         marker = :circle, markersize = MARKER_SZ - 2.5)
            end
        end
        for p in pred
            miss = p.mode === :missing
            scatter!(ax_eta, [Float64(p.N)], [miss ? p.eta_pred : p.eta_used];
                     conv_marker_style(cols[p.k], p.restarted)...,
                     marker = miss ? :xcross : marks[p.k], markersize = MARKER_SZ)
        end
        annot!(ax_eta, (0.97, 0.95), LBL.eta_track; align = (:right, :top))

        have = [p for p in pred if p.mode !== :missing]
        anchor_tot = first(p.tot for p in have if p.N == N0)
        refline_h!(ax_q, anchor_tot)
        for p in have
            errorbars!(ax_q, [Float64(p.N)], [p.tot], [DISS_ERR_NSIGMA * p.sd],
                       [DISS_ERR_NSIGMA * p.sd]; color = cols[p.k],
                       linewidth = LW_MINOR, whiskerwidth = 4)
        end
        lines!(ax_q, Float64[p.N for p in have], Float64[p.tot for p in have];
               color = C_TOTAL, linewidth = LW_THIN)
        for p in have
            scatter!(ax_q, [Float64(p.N)], [p.tot]; conv_marker_style(cols[p.k], p.restarted)...,
                     marker = marks[p.k], markersize = MARKER_SZ)
        end

        for ax in axs
            xlims!(ax, LIMITS.res...)
            ax.xticks = lin_ticks([Int(r.N) for r in runs])
        end
        ylims!(ax_eta, LIMITS.eta_n...); ax_eta.yticks = decade_ticks(LIMITS.eta_n)
        ylims!(ax_q, LIMITS.diss_eq...); ax_q.yticks = lin_ticks([0.2, 0.5, 1.0])

        align_ylabels!(axs)
        rowgap!(gl, ROW_GAP)
        fit_width!(fig, axs, COL_W)
        emit(fig, "numerical_dissipation")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    (isempty(cfg.figs) || "DISSIPATION_CONVERGENCE" in cfg.figs) && make_dissipation_convergence()
    (isempty(cfg.figs) || "NUMERICAL_DISSIPATION"   in cfg.figs) && make_numerical_dissipation()
end
