# Measure convergence rows from cached histories using the fresh/restart time windows.
# Input channels are already normalized by driving power.
# Print means and ±3σ temporal scatter; do not overwrite the frozen table.

include(joinpath(@__DIR__, "..", "cache_io.jl"))
using Printf, Statistics

"""Return means and temporal sample standard deviations over the fresh/restart window.
Sum channels sample by sample before measuring total scatter to retain covariance."""
function conv_row(run::AbstractString)
    rc = run_cache(run)
    h  = rc.hst
    for k in (:t_eddy, :ohm_tot, :visc_tot, :ohm_win, :visc_win)
        haskey(h, k) || error("conv_point: $(rc.path) carries no hst/$k — reduce this run first.")
    end
    t = Float64.(h.t_eddy)
    window = conv_history_window(t)
    w = window.w
    ch = (ohm     = Float64.(h.ohm_tot),  visc    = Float64.(h.visc_tot),
          ohm_ha  = Float64.(h.ohm_win),  visc_ha = Float64.(h.visc_win))
    mv(v) = (mean(v[w]), std(v[w]))
    return (run = String(run), nx1 = Int(rc.attr["nx1"]), eta = Float64(rc.attr["eta_ohm"]),
            n = length(w), t_lo = t[first(w)], t_hi = t[last(w)],
            restarted = window.restarted, window_rule = window.rule,
            ohm = mv(ch.ohm), visc = mv(ch.visc), tot = mv(ch.ohm .+ ch.visc),
            ohm_ha = mv(ch.ohm_ha), visc_ha = mv(ch.visc_ha),
            tot_ha = mv(ch.ohm_ha .+ ch.visc_ha))
end

# History channels, distinct from the renderer’s row-layout constant.
const CONV_POINT_FIELDS = (:ohm, :visc, :tot, :ohm_ha, :visc_ha, :tot_ha)

"""Print measured values beside the matching frozen convergence-table entry."""
function compare_to_table(r)
    ic = findfirst(c -> c.N == r.nx1, CONVERGENCE_RUNS)
    ic === nothing && return nothing
    c = CONVERGENCE_RUNS[ic]
    j = findfirst(e -> isapprox(e, r.eta; rtol = 1e-6), c.eta)
    j === nothing && return nothing
    println("    against the transcribed table (", c.source, ")")
    for f in CONV_POINT_FIELDS
        hasproperty(c, f) || continue
        meas, tab = getfield(r, f)[1], getfield(c, f)[j]
        @printf("      %-9s measured %8.4f   table %8.4f   Δ %+7.4f\n", f, meas, tab, meas - tab)
    end
    return nothing
end

"""Print measured convergence rows for the selected mesh from cached histories.
The frozen table is not modified."""
function conv_point(cfg)

    rows = Any[]
    for name in unique(vcat([cfg.run], CONV_HISTORY_RUNS))
        isfile(run_cache_path(name)) || continue
        r = try conv_row(name) catch err
            @warn "conv_point: skipping \"$name\" — " * first(split(sprint(showerror, err), '\n'))
            continue
        end
        push!(rows, r)
    end
    isempty(rows) && error("conv_point: no cached history for \"$(cfg.run)\" — reduce it first.")
    mesh = first(rows).nx1
    filter!(r -> r.nx1 == mesh, rows)        # Fit one resolution at a time.
    sort!(rows; by = r -> r.eta)

    println("\n$(mesh)³ — $(length(rows)) η value(s), from the cached .hst of each run")
    for r in rows
        @printf("\n  %s  η = %.3g   window t/t_eddy ∈ [%.2f, %.2f], %d samples\n",
                r.run, r.eta, r.t_lo, r.t_hi, r.n)
        println("    window rule: ", r.window_rule, " (restarted = ", r.restarted, ")")
        r.n < 100 && @warn "only $(r.n) samples in \"$(r.run)\"'s window — σ is noisy; say so wherever this row is used."
        println("    channel       mean        σ       ±3σ")
        for f in CONV_POINT_FIELDS
            m, s = getfield(r, f)
            @printf("    %-9s %9.4f %8.4f %9.4f\n", f, m, s, 3s)
        end
        compare_to_table(r)
    end

    # Print in the table format used by production/runs.jl.
    fmt_vec(f, i) = "[" * join([@sprintf("%.4f", getfield(r, f)[i]) for r in rows], ", ") * "]"
    println("\n─── paste into CONVERGENCE_RUNS (production/runs.jl) ───")
    @printf("    (N = %d,\n", mesh)
    @printf("     source = \"%s; .hst time averages; see per-point windows\",\n",
            join([r.run for r in rows], " / "))
    println("     run_names = ", repr([r.run for r in rows]), ",")
    println("     restarted = ", repr([r.restarted for r in rows]), ",")
    println("     window_rule = ", repr([r.window_rule for r in rows]), ",")
    println("     window_teddy = ", repr([(r.t_lo, r.t_hi) for r in rows]), ",")
    println("     samples = ", repr([r.n for r in rows]), ",")
    println("     err_nsigma = 3,             # the *_err below are ±3σ, as the other rows are")
    println("     eta      = [" * join([@sprintf("%.4e", r.eta) for r in rows], ", ") * "],")
    for f in CONV_POINT_FIELDS
        @printf("     %-11s = %s,\n", string(f), fmt_vec(f, 1))
        @printf("     %-11s = %s,\n", string(f) * "_err",
                "[" * join([@sprintf("%.4f", 3 * getfield(r, f)[2]) for r in rows], ", ") * "]")
    end
    println("    ),")
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli()
    banner(cfg)
    conv_point(cfg)
end
