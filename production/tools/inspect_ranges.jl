# Report finite positive ranges of cached quantities for checking display limits.
include(joinpath(@__DIR__, "..", "cache_io.jl"))
using Printf, Statistics

# Prefix helper names because this file is included into the driver’s namespace.
function _q(v; ps = (0.001, 0.01, 0.5, 0.99, 0.999, 1.0))
    x = Float64[a for a in vec(v) if isfinite(a) && a > 0]
    isempty(x) && return nothing
    sort!(x)
    return [x[clamp(ceil(Int, p * length(x)), 1, length(x))] for p in ps]
end
_fmtq(v) = v === nothing ? "        —" : join([@sprintf("%9.2e", x) for x in v], " ")

"""Report cached quantity ranges without modifying data or display settings."""
function inspect_ranges(cfg)
    snaps = production_series(cfg.run)
    rc = run_cache(cfg.run)
    println("t/t_eddy = ", join([@sprintf("%.2f", s.t_eddy) for s in snaps], ", "))
    println("dedt_heat_cgs = ", rc.attr["dedt_heat_cgs"], "   heat_tcut_frac = ", rc.attr["heat_tcut_frac"],
            "   T0 = ", rc.attr["temp0_cgs"], " K")
    println("\nSLICES (last snapshot)  quantiles: 0.1%  1%  50%  99%  99.9%  max")
    s = last(snaps)
    for f in (:rho, :T, :beta, :ohm, :visc, :ratio_tot)
        @printf("  %-10s %s\n", f, _fmtq(_q(getfield(s.slices, f))))
    end
    println("\nPROFILES  (min .. max over ALL 4 snapshots, both weightings)")
    for m in (:volume, :mass), qq in (:pdf, :rho, :Ms, :vA, :beta, :cool, :ohm, :visc,
                                      :frac_ohm, :frac_visc, :frac_tot)
        lo, hi = Inf, -Inf
        for sn in snaps
            p = prof(sn, m, qq)
            for a in p.v; (isfinite(a) && a > 0) && (lo = min(lo, a); hi = max(hi, a)); end
        end
        @printf("  %-7s %-10s %9.2e .. %9.2e\n", m, qq, lo, hi)
    end
    println("\nT axis: profile bin centres span ", @sprintf("%.2e .. %.2e", minimum(prof(s,:volume,:pdf).T), maximum(prof(s,:volume,:pdf).T)), " T/T0")
    println("\nSPECTRA  kn ", @sprintf("%.2e .. %.2e", minimum(s.spectra.kn), maximum(s.spectra.kn)),
            "   k^5/3 E ", _fmtq(_q(s.spectra.Ek)), "\n           k^5/3 M ", _fmtq(_q(s.spectra.Mk)))
    println("\nPHASE  counts ", _fmtq(_q(s.phase.H_ohm)), "  (ohm)\n              ", _fmtq(_q(s.phase.H_visc)), "  (visc)")
    println("       clipped: ohm ", s.attr["phase_n_clipped_ohm"], "  visc ", s.attr["phase_n_clipped_visc"])
    println("\nCOOLING TABLE  T ", @sprintf("%.2e .. %.2e K", minimum(rc.cooling.T), maximum(rc.cooling.T)),
            "   Lambda ", @sprintf("%.2e .. %.2e", minimum(rc.cooling.Lambda), maximum(rc.cooling.Lambda)))
    println("\nHST keys: ", join(sort(String.(collect(keys(rc.hst)))), ", "))
    if haskey(rc.hst, :all_tot)
        println("  all_tot  ", @sprintf("%.3f .. %.3f", minimum(filter(isfinite, rc.hst.all_tot)), maximum(filter(isfinite, rc.hst.all_tot))))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    inspect_ranges(cfg)
end
