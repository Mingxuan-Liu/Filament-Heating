# Production driver: preflight, reduction, numerical summaries, rendering, verification.
# Use --stage plot for cache-only rendering.

if abspath(PROGRAM_FILE) == @__FILE__
    println("Loading production pipeline (Julia $VERSION); no simulation fields read yet.")
    flush(stdout)
end

include(joinpath(@__DIR__, "reduce.jl"))      # → runs.jl → apj_style.jl → evolution.jl
include(joinpath(@__DIR__, "cache_io.jl"))

include(joinpath(@__DIR__, "snapshot_maps.jl"))
include(joinpath(@__DIR__, "profiles.jl"))
include(joinpath(@__DIR__, "dissipation_convergence.jl"))
include(joinpath(@__DIR__, "cooling_equilibria.jl"))
include(joinpath(@__DIR__, "magnetic_spectra.jl"))
include(joinpath(@__DIR__, "phase_diagrams.jl"))
include(joinpath(@__DIR__, "survey_history.jl"))

# Load the preflight and numerical report helpers into the shared process.
include(joinpath(@__DIR__, "tools", "preflight.jl"))
include(joinpath(@__DIR__, "tools", "conv_point.jl"))
include(joinpath(@__DIR__, "tools", "inspect_ranges.jl"))

"""Product names and their cache-only renderers."""
const FIGURE_TABLE = [
    ("snapshot_maps",          cfg -> make_snapshot_maps(snapshot_maps_run(cfg))),
    ("profiles_volume",        cfg -> make_profiles(cfg.run; method = :volume)),
    ("heating_cooling_volume", cfg -> make_heating_cooling(cfg.run; method = :volume)),
    ("profiles_mass",          cfg -> make_profiles(cfg.run; method = :mass)),
    ("heating_cooling_mass",   cfg -> make_heating_cooling(cfg.run; method = :mass)),
    ("dissipation_convergence", cfg -> make_dissipation_convergence()),
    ("numerical_dissipation",  cfg -> make_numerical_dissipation()),
    ("cooling_equilibria",     cfg -> make_cooling_equilibria(cfg.run)),
    ("magnetic_spectra",       cfg -> make_magnetic_spectra(cfg)),
    ("phase_diagrams",         cfg -> make_phase_diagrams(cfg.run)),
    ("heating_correlation",    cfg -> make_heating_correlation(cfg.run)),
    ("survey_history",         cfg -> make_survey_history(; production = cfg.production)),
]

# Appendix spectra and emissivity maps have separate native-cache entry points.
const PAPER_FIGURES = [uppercase(n) for (n, _) in FIGURE_TABLE if
                       !(n in ("magnetic_spectra", "phase_diagrams", "heating_correlation"))]

"""Validate requested product names before reduction begins."""
function validate_figs(cfg)
    known   = [uppercase(n) for (n, _) in FIGURE_TABLE]
    wanted  = isempty(cfg.figs) ? PAPER_FIGURES : cfg.figs
    unknown = setdiff(wanted, known)
    isempty(unknown) || error("--figs: unknown name(s) $(join(unknown, ", ")).\n" *
                              "Known: $(join([n for (n, _) in FIGURE_TABLE], ", "))")
    return wanted
end

"""Render selected figures and report failures without suppressing successful products."""
function plot_all(cfg)
    wanted = validate_figs(cfg)
    written, failed = String[], String[]
    for (name, build) in FIGURE_TABLE
        uppercase(name) in wanted || continue
        println("\n▸ $name"); flush(stdout)
        try
            p = build(cfg)
            p === nothing ? push!(failed, name) : push!(written, p)
        catch err
            cfg.production && rethrow()
            @error "$name failed — continuing (test mode)" exception = (err, catch_backtrace())
            push!(failed, name)
        end
    end
    println("\n" * "─"^78)
    println("Wrote $(length(written)) figure(s) → $FIG_DIR")
    for p in written
        println("  ", basename(p), "   ", round(filesize(p) / 1e6; digits = 2), " MB")
    end
    isempty(failed) || println("NOT written: ", join(failed, ", "))
    println("Previews (200 dpi, LOOK AT THEM): $PREVIEW_DIR")
    println("─"^78)
    return written
end

"""
    _report(what, f)

Run a REPORT — something that prints numbers and builds nothing. Never fatal: a figure set
must not fail because a report could not be printed.
"""
function _report(what::AbstractString, f)
    println("\n" * "─"^78); println("▸ $what"); flush(stdout)
    try
        f()
    catch err
        @warn "$what could not be produced — continuing" exception = (err, catch_backtrace())
    end
    return nothing
end

"""Run mechanical PDF checks only for products created by this build.
Missing verification tools and failed checks are reported separately; neither is fatal.
`--no-verify` skips verification."""
function verify_figures(built::AbstractVector = String[])
    script = joinpath(@__DIR__, "tools", "verify_figures.sh")
    isfile(script) || return nothing
    println("\n" * "─"^78); println("▸ verify"); flush(stdout)
    names = [first(splitext(basename(String(p)))) for p in built]
    cmd   = addenv(`bash $script`, "APJ_VERIFY_FIGURES" => join(names, " "))
    proc  = run(ignorestatus(Cmd(cmd; dir = REPO_ROOT)))
    if proc.exitcode == 2
        @warn "the mechanical checks could not run here — they need a tool this machine " *
              "does not have (see above). The figures themselves were built."
    elseif proc.exitcode != 0
        @warn "verification reported problems — see the lines above"
    end
    return nothing
end

"""Run preflight, reduction, numerical reports, plotting, and PDF checks.
`--stage` selects a build stage; `--figs` selects products."""
function main()
    configure_runtime()
    cfg = parse_cli()
    banner(cfg)
    validate_figs(cfg)          # a typo in --figs costs a second here, not a whole reduction

    if cfg.stage == :preflight
        preflight(cfg) || error("Preflight found blockers (above). Nothing was reduced or plotted.")
        println("Preflight complete. Nothing was reduced or plotted.")
        return nothing
    end

    if cfg.stage in (:reduce, :all)
        if !preflight(cfg)
            cfg.production &&
                error("PRODUCTION mode: preflight found blockers (above). Nothing was reduced.")
            @warn "preflight found blockers (above) — continuing in TEST mode; expect gaps."
        end
        reduce_all(cfg; force = cfg.force)
        if !snapshot_maps_only(cfg)
            _report("measured convergence row (paste into CONVERGENCE_RUNS)", () -> conv_point(cfg))
            _report("measured ranges (re-freeze apj_style.jl from these)",    () -> inspect_ranges(cfg))
        end
    end

    written = cfg.stage in (:plot, :all) ? plot_all(cfg) : String[]
    cfg.stage in (:plot, :all) && cfg.verify && verify_figures(written)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
