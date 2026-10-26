# Magnetic energy summed in logarithmic shells, multiplied by k^(5/3).
# Use each selected run’s latest cached spectrum; report its actual time.
# The shell sums are not divided by shell width.

include(joinpath(@__DIR__, "cache_io.jl"))

"""Format resolution and diffusivity in one LaTeX label without nested math delimiters."""
function spectra_label(nx1::Integer, eta::Real; with_res::Bool = true)
    eta_body = strip(string(eta_label(eta)), '$')
    with_res || return L"%$(eta_body)"
    res = strip(string(res_label(nx1)), '$')
    return L"%$(res),\; %$(eta_body)"
end

"""Select intended survey runs with raw data or snapshot caches.
Missing production members fail; test mode can fall back to cfg.run."""
function spectra_runs_for(cfg)
    # History-only run caches do not contain a usable snapshot spectrum.
    have_cache = [String(n) for n in SPECTRA_RUNS if has_snapshot_cache(n)]
    names = resolve_runs([n for n in SPECTRA_RUNS if !(String(n) in have_cache)];
                         production = cfg.production)
    names = [String(n) for n in SPECTRA_RUNS if String(n) in names || String(n) in have_cache]
    # Keep the controlled survey separate from the test-run fallback.
    isempty(names) || return names
    @warn "magnetic_spectra: no member of SPECTRA_RUNS is available — falling back to " *
          "\"$(cfg.run)\" alone. That is NOT the η scan this figure exists to show."
    return [String(cfg.run)]
end

"""Load the latest cached spectrum per run, retaining resolution, diffusivity, and time.
Missing spectra fail in production mode and warn in test mode."""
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
        push!(series, (run    = String(name),
                       nx1    = Int(get(rc.attr, "nx1", 0)),
                       eta    = Float64(get(rc.attr, "eta_ohm", NaN)),
                       t_eddy = s.t_eddy,
                       kn     = s.spectra.kn_s,
                       Mk     = s.spectra.Mk_s))
    end
    sort!(series; by = s -> (s.nx1, -s.eta))
    return series
end

"""Report spectrum coordinates outside the fixed plotting limits."""
function warn_if_clipped(series)
    for s in series
        k, M = finite_pairs(s.kn, s.Mk)
        isempty(M) && continue
        maximum(M) > LIMITS.Mk[2] &&
            @warn "the magnetic-spectra figure: \"$(s.run)\" peaks at k^{5/3}M(k) = $(round(maximum(M); digits = 2)), " *
                  "above LIMITS.Mk = $(LIMITS.Mk) — the top of that curve is CLIPPED. " *
                  "Widen it in apj_style.jl: Mk = pad_decades(-2, 2)"
        maximum(k) > LIMITS.kn[2] &&
            @warn "the magnetic-spectra figure: \"$(s.run)\" reaches kL/2π = $(round(maximum(k); digits = 1)), " *
                  "past LIMITS.kn = $(LIMITS.kn) — its Nyquist end is CLIPPED."
    end
    return nothing
end

"""Render the selected cached magnetic spectra with a shared diffusivity legend."""
function make_magnetic_spectra(cfg)
    names  = spectra_runs_for(cfg)
    series = spectra_series(names; production = cfg.production)
    # Test-mode fallback is allowed only after checking actual spectrum availability.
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
              "and the figure exists to overlay several runs at different Nyquist limits."

    # Report any test-run fallback outside the intended survey.
    extras = [s.run for s in series if !(s.run in SPECTRA_RUNS)]
    isempty(extras) ||
        @warn "the magnetic-spectra figure: $(join(extras, ", ")) is drawn but is NOT in SPECTRA_RUNS — it was " *
              "appended so the figure is never empty. It may differ from the intended series " *
              "in more than η (conduction, heating cutoff); check before this figure ships."

    @info "magnetic_spectra: " * join(["$(s.run) ($(s.nx1)³, η = $(s.eta), " *
                              "t/t_eddy = $(round(s.t_eddy; digits = 2)))" for s in series], "; ")
    warn_if_clipped(series)

    with_theme(APJ_THEME) do
        pw = COL_W - 44
        ph = 0.68 * pw
        fig = apj_figure(:single; height = ph + 34)     # + x tick labels, x label, padding
        gl  = fig[1, 1] = GridLayout()

        ax = Axis(gl[1, 1]; width = pw, height = ph,
                  xlabel = LBL.k, ylabel = LBL.Mk, loglog()...)

        one_res = length(unique(s.nx1 for s in series)) == 1
        cols = series_colors(length(series))
        for (i, s) in enumerate(series)
            k, M = finite_pairs(s.kn, s.Mk)
            lines!(ax, k, M; color = cols[i], linestyle = LS_DATA,
                   label = spectra_label(s.nx1, s.eta; with_res = !one_res))
        end

        xlims!(ax, LIMITS.kn...)
        ylims!(ax, LIMITS.Mk...)
        # Explicit ticks resolve the short logarithmic wavenumber range.
        ax.xticks = lin_ticks([2, 5, 10, 20, 50, 100, 200])
        axislegend(ax; SPECTRA_LEGEND_STYLE...)

        fit_width!(fig, [ax], COL_W)
        emit(fig, "magnetic_spectra")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    make_magnetic_spectra(cfg)
end
