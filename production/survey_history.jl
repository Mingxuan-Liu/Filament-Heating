# 512³ survey histories from run-level caches.
# Mean_Ms is a volume integral and is divided by the domain volume.
# Edot_cool is the signed net source, including applied background heating.
# Explicit heating columns are already normalized by driving power.

include(joinpath(@__DIR__, "cache_io.jl"))

# Use the shared averaging threshold for the reference line and reported means.

"""Check that the run name and recorded diffusivity agree before labeling a curve."""
function _check_eta_name(run::AbstractString, eta::Real)
    if endswith(run, "_ideal")
        eta < 1e-7 || error("survey_history: $run is named ideal but its athinput has η = $eta")
        return nothing
    end
    m = match(r"_eta([0-9.]+e-?[0-9]+)$", run)
    m === nothing && return nothing
    named = tryparse(Float64, m.captures[1])
    (named !== nothing && isapprox(eta, named; rtol = 1e-6)) ||
        error("survey_history: $run's athinput has η = $eta — the directory name says " *
              "$(m.captures[1]). Resolve which one the data ran at before plotting it.")
    return nothing
end

"""Read cached time, volume-mean Mach number, net thermal source, and explicit heating.
Time is in eddy units and powers are normalized by driving. Missing production caches fail."""
function history_series(runs = HISTORY_RUNS; production::Bool = false)
    series = NamedTuple[]
    absent = String[]
    for r in runs
        isfile(run_cache_path(r)) || (push!(absent, String(r)); continue)
        rc = run_cache(r)
        for k in (:t_eddy, :Mean_Ms, :Edot_cool, :all_tot)
            haskey(rc.hst, k) || error("survey_history: $(rc.path) has no hst/$k — " *
                                       "re-run `production/make_all.jl --stage reduce`.")
        end
        haskey(rc.attr, "V_domain") ||
            error("survey_history: $(rc.path) predates the V_domain attribute — " *
                  "re-run `production/make_all.jl --stage reduce`.")
        eta  = Float64(rc.attr["eta_ohm"])
        _check_eta_name(r, eta)
        dedt = Float64(rc.attr["dedt"])
        (isfinite(dedt) && dedt > 0) || error("survey_history: $r has no usable dedt ($dedt)")
        push!(series, (run  = String(r), nx1 = Int(rc.attr["nx1"]), eta = eta, dedt = dedt,
                       t    = Float64.(rc.hst.t_eddy),
                       Ms   = Float64.(rc.hst.Mean_Ms) ./ Float64(rc.attr["V_domain"]),
                       cool = Float64.(rc.hst.Edot_cool) ./ dedt,
                       diss = Float64.(rc.hst.all_tot)))
    end
    if !isempty(absent)
        msg = "survey_history: no run.h5 for " * join(absent, ", ") *
              " — reduce with `production/make_all.jl --stage reduce`"
        production ? error("PRODUCTION mode: " * msg) : @warn "SKIPPING — " * msg
    end
    return series
end

_mean(x) = sum(x) / length(x)

"""Print means over the averaging interval and compare heating with the frozen table.
Also report changes between interval halves."""
function history_summary(series)
    ic = findfirst(c -> c.N == first(series).nx1, CONVERGENCE_RUNS)
    println("  saturated means over t/t_eddy ≥ $(SAT_T_EDDY):")
    println("    run               ⟨M_s⟩_V   Ė_cool/Ė_inj   Q_tot/Ė_inj   table Q_tot (±3σ)")
    for s in series
        w = s.t .>= SAT_T_EDDY
        any(w) || (println("    $(rpad(s.run, 17)) does not reach $(SAT_T_EDDY) t_eddy"); continue)
        ms, ec, q = _mean(s.Ms[w]), _mean(s.cool[w]), _mean(s.diss[w])
        ref = "—"
        if ic !== nothing && s.eta > 0
            c = CONVERGENCE_RUNS[ic]
            j = findfirst(e -> isapprox(e, s.eta; rtol = 1e-6), c.eta)
            if j !== nothing && hasproperty(c, :tot_err)
                ref = @sprintf("%.4f ± %.4f", c.tot[j], c.tot_err[j])
                abs(q - c.tot[j]) <= c.tot_err[j] ||
                    @warn "survey_history: $(s.run) ⟨Q_tot⟩ = $(round(q; digits = 4)) is " *
                          "outside the table's $(ref)"
            end
        end
        @printf("    %-17s %7.3f   %+10.3f    %10.4f     %s\n", s.run, ms, ec, q, ref)
    end

    # Report drift between halves of the averaging window.
    println("  drift of the mean, second vs first half of t/t_eddy ≥ $(SAT_T_EDDY) (worst run):")
    for (lab, key) in (("⟨M_s⟩_V", :Ms), ("Ė_cool/Ė_inj", :cool), ("Q_tot/Ė_inj", :diss))
        worst, who = 0.0, "—"
        for s in series
            key === :diss && s.eta == 0 && continue      # identically zero: no drift to speak of
            w = findall(>=(SAT_T_EDDY), s.t)
            length(w) >= 2 || continue
            y = getfield(s, key)
            h = length(w) ÷ 2
            d = (_mean(y[w[h+1:end]]) - _mean(y[w[1:h]])) / abs(_mean(y[w]))
            if abs(d) > abs(worst)
                worst, who = d, s.run
            end
        end
        @printf("    %-14s %+6.1f %%  (%s)\n", lab, 100 * worst, who)
    end
end

"""Report history values outside the displayed ranges."""
function history_clipping(series)
    for (lab, key, lims) in (("⟨M_s⟩_V", :Ms, LIMITS.Ms_V),
                             ("Ė_cool/Ė_inj", :cool, LIMITS.cool_net),
                             ("Q_tot/Ė_inj", :diss, LIMITS.diss))
        n_out, n_all, t_last = 0, 0, 0.0
        for s in series, i in eachindex(s.t)
            y = getfield(s, key)[i]
            (s.t[i] > 0 && isfinite(y)) || continue
            key === :diss && y <= 0 && continue          # not drawable on a log axis
            n_all += 1
            if !(lims[1] <= y <= lims[2])
                n_out += 1
                t_last = max(t_last, s.t[i])
            end
        end
        @printf("  %-14s %4d of %5d samples outside the frame, the last at t = %.3f t_eddy\n",
                lab, n_out, n_all, t_last)
    end
end

"""Render the three history diagnostics with common diffusivity ordering."""
function make_survey_history(; runs = HISTORY_RUNS, production::Bool = false,
                               name::AbstractString = "survey_history")
    series = history_series(runs; production = production)
    if isempty(series)
        @warn "survey_history: no run of HISTORY_RUNS has a cached history — nothing drawn."
        return nothing
    end
    meshes = unique(s.nx1 for s in series)
    length(meshes) == 1 ||
        error("survey_history: mixed meshes $meshes — HISTORY_RUNS must be ONE survey.")
    length(unique(s.dedt for s in series)) == 1 ||
        @warn "survey_history: the runs do not share dedt — each is normalised by its own."
    unl = unlisted_history_runs()
    isempty(unl) || @warn "survey_history: present but not in HISTORY_RUNS: $(join(unl, ", "))"

    by_eta_desc = sortperm([s.eta for s in series]; rev = true)
    ramp = series_colors(length(series))
    cols = similar(ramp)
    for (rank, i) in enumerate(by_eta_desc)
        cols[i] = ramp[rank]
    end
    t_end = maximum(last(s.t) for s in series)

    println("  $(length(series)) run(s) at $(only(meshes))³, t/t_eddy ∈ [0, $(round(t_end; digits = 2))]")
    history_summary(series)
    history_clipping(series)

    with_theme(APJ_THEME) do
        n  = 3
        pw = COL_W - 44                 # a seed: fit_width! makes the page exactly COL_W
        ph = HISTORY_ASPECT * pw
        fig = apj_figure(:single; height = n * ph + (n - 1) * ROW_GAP + 90)
        gl  = fig[1, 1] = GridLayout()
        axs = stack_axes!(gl, n; panel_h = ph, xlabel = LBL.time,
                          ylabels = [LBL.Ms_V, LBL.cool_net, LBL.dissT])
        foreach(ax -> ax.width = pw, axs)
        ax_ms, ax_cool, ax_diss = axs
        # Set positive limits before enabling a logarithmic scale.
        ylims!(ax_diss, LIMITS.diss...)
        ax_diss.yscale = log10

        refline_h!(ax_cool, -1.0)       # steady E_tot: net source term balances injection
        refline_h!(ax_diss, 1.0)        # explicit dissipation = injection
        # Mark the averaging interval once across the three panels.
        foreach(ax -> refline_v!(ax, SAT_T_EDDY), axs)
        annot!(ax_ms, (SAT_T_EDDY / t_end + 0.02, 0.965), LBL.saturated;
               align = (:left, :top), color = C_REF)

        for i in by_eta_desc
            s = series[i]
            lines!(ax_ms, s.t, s.Ms; color = cols[i], linewidth = LW_THIN)
            live = s.t .> 0             # the t = 0 row precedes the first source step
            lines!(ax_cool, s.t[live], s.cool[live]; color = cols[i], linewidth = LW_THIN)
            # Ideal runs and initial states can have exactly zero explicit heating.
            y = [(isfinite(v) && v > 0) ? v : NaN for v in s.diss]
            any(isfinite, y) && lines!(ax_diss, s.t, y; color = cols[i], linewidth = LW_THIN)
        end

        xt = lin_ticks(0:floor(Int, t_end))
        for ax in axs
            xlims!(ax, 0.0, t_end)      # every run starts at 0 and ends at the latest end
            ax.xticks = xt
        end
        ylims!(ax_ms, LIMITS.Ms_V...)
        ax_ms.yticks = lin_ticks([5, 10, 15])
        ylims!(ax_cool, LIMITS.cool_net...)
        ax_cool.yticks = lin_ticks(-2:2)
        ax_diss.yticks = decade_ticks(LIMITS.diss; pad = 0.30)
        ax_diss.yminorticks = IntervalsBetween(9)

        # Keep the nine-entry legend within the page width.
        order = sortperm([s.eta for s in series])
        leg = Legend(gl[n + 1, 1],
                     [LineElement(color = cols[i], linewidth = LW_CURVE) for i in order],
                     [eta_label(series[i].eta) for i in order];
                     orientation = :horizontal, nbanks = 3, colgap = 8, halign = :right)
        rowgap!(gl, ROW_GAP)            # stack_axes! set the gaps before the legend row existed

        align_ylabels!(axs)
        fit_width!(fig, axs, COL_W)
        lb = leg.layoutobservables.computedbbox[]
        x0, x1, W = minimum(lb)[1], maximum(lb)[1], fig.scene.viewport[].widths[1]
        println("  η legend spans $(round(x0; digits = 1))–$(round(x1; digits = 1)) pt " *
                "of a $(round(W; digits = 1)) pt page")
        (x0 >= 0 && x1 <= W) || @warn "survey_history: the η legend is clipped by the page."
        emit(fig, name)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    make_survey_history(; production = cfg.production)
end
