# Paired-history statistics for the selected Hα heating fractions. This file has
# no I/O; the caller supplies a small run_cache result, never simulation fields.
using Statistics

if !@isdefined(_CONVERGENCE_FRACTION_STATISTICS_LOADED)
const _CONVERGENCE_FRACTION_STATISTICS_LOADED = true

const CONV_FRACTION_RUN_NAMES = Dict(
    (128, 1.3e-2) => "128_eta1.3e-2",
    (256, 5.0e-3) => "256_eta5e-3",
    (512, 2.0e-3) => "512_eta2e-3",
    (512, 3.0e-3) => "512_eta3e-3",
    (1024, 8.0e-4) => "1024_eta8e-4",
    (2048, 3.0e-4) => "2048_eta3e-4",
)

"""
    conv_fraction_run_name(point)

Return the verified history source for the point's resolution and actual sampled
resistivity. A resolution alone cannot identify a run when multiple diffusivities
are selected. The lookup never rounds to a neighboring simulation.
"""
function conv_fraction_run_name(point)
    name = get(CONV_FRACTION_RUN_NAMES, (point.N, Float64(point.eta)), nothing)
    name === nothing &&
        throw(ArgumentError("no verified history source for N=$(point.N), η=$(point.eta)"))
    return name
end

"""
    conv_fraction_statistics(time, teddy, total, window; restarted=false)

Use the original fresh/restart averaging rule on paired history samples: fresh
records use elapsed t/t_eddy ≥ 2, and restarts use the final two thirds of their
elapsed time span. `time` is code time; `teddy` is absolute t/t_eddy.

The central fraction is mean(window)/mean(total). `sigma_instantaneous` is the
sample standard deviation of window(t)/total(t) over exactly the same samples.
It describes temporal scatter, not a standard error or confidence interval on
the central fraction. No numerator/denominator independence is assumed.

Only samples in the selected window enter the statistics. Initial zero heating
outside that window is allowed; invalid selected samples are errors, not dropped.
"""
function conv_fraction_statistics(time::AbstractVector, teddy::AbstractVector,
                                  total::AbstractVector, window::AbstractVector;
                                  restarted::Bool = false)
    n = length(time)
    length(teddy) == length(total) == length(window) == n ||
        throw(DimensionMismatch("time, eddy time, total heating, and window heating must have equal lengths"))
    n > 0 || throw(ArgumentError("empty convergence history"))
    tc, te = Float64.(time), Float64.(teddy)
    all(isfinite, tc) && all(isfinite, te) ||
        throw(ArgumentError("convergence history times must be finite"))
    all(>(0), diff(tc)) && all(>(0), diff(te)) ||
        throw(ArgumentError("convergence history times must be strictly increasing"))
    elapsed = te .- first(te)
    start = restarted ? last(elapsed) - (2 / 3) * last(elapsed) : 2.0
    selected = findall(>=(start), elapsed)
    length(selected) >= 2 ||
        throw(ArgumentError("fewer than two samples in the selected convergence window"))
    b, a = Float64.(total[selected]), Float64.(window[selected])
    for i in eachindex(a, b)
        isfinite(b[i]) && b[i] > 0 ||
            throw(DomainError(b[i], "total heating must be finite and positive at selected sample $(selected[i])"))
        isfinite(a[i]) && 0 <= a[i] <= b[i] ||
            throw(DomainError(a[i], "window heating must be finite and between zero and total heating at selected sample $(selected[i])"))
    end
    mean_total, mean_window = mean(b), mean(a)
    instantaneous = a ./ b
    return (samples = length(selected),
            window_code = (tc[first(selected)], tc[last(selected)]),
            mean_total = mean_total, mean_window = mean_window,
            chi = mean_window / mean_total,
            sigma_instantaneous = std(instantaneous; corrected = true),
            mean_instantaneous = mean(instantaneous))
end

"""
    cached_conv_fraction_statistics(run, point; rc, temperature_window=HALPHA_T_WINDOW_K)

Validate a supplied `run_cache` against one selected frozen-table point before
using its paired-history scatter. `rc` is required so this function never opens
files. The default temperature window comes from production/runs.jl; standalone
tests can supply it explicitly.

The 5.1e-5 mean tolerance allows rounding of the table to four decimals. High-
resolution sample counts and recorded code-time windows are also enforced. A
different similarly named run is not an acceptable source of an error bar.
"""
function cached_conv_fraction_statistics(run, point; rc,
                                         temperature_window = HALPHA_T_WINDOW_K,
                                         mean_atol::Real = 5.1e-5)
    isfinite(mean_atol) && mean_atol >= 0 ||
        throw(ArgumentError("mean rounding tolerance must be finite and nonnegative"))
    run.N == point.N || throw(ArgumentError("selected resolution does not match the convergence series"))
    i = point.index
    i in eachindex(run.eta, run.tot, run.tot_ha) ||
        throw(BoundsError(run.eta, i))
    expected_name = conv_fraction_run_name(point)
    String(rc.run) == expected_name ||
        throw(ArgumentError("expected history for $expected_name, got $(rc.run)"))
    hasproperty(run, :run_names) && run.run_names[i] != expected_name &&
        throw(ArgumentError("frozen-table run identity disagrees with selected history"))
    attr = rc.attr
    required_attr(key) = haskey(attr, key) ? attr[key] :
        throw(ArgumentError("history cache is missing attribute $key"))
    String(required_attr("run")) == expected_name ||
        throw(ArgumentError("history cache run attribute does not match $expected_name"))
    all(Int(required_attr(key)) == run.N for key in ("nx1", "nx2", "nx3")) ||
        throw(ArgumentError("history cache effective grid does not match $(run.N)³"))
    cached_eta = Float64(required_attr("eta_ohm"))
    cached_nu = Float64(required_attr("nu_iso"))
    isapprox(cached_eta, point.eta; rtol = 1e-10, atol = 0) &&
        isapprox(cached_nu, point.eta; rtol = 1e-10, atol = 0) &&
        isapprox(run.eta[i], point.eta; rtol = 1e-10, atol = 0) ||
        throw(ArgumentError("history cache resistivity and viscosity must both match the selected point"))
    for (key, bound) in zip(("halpha_T_lo_K", "halpha_T_hi_K"), temperature_window)
        Float64(required_attr(key)) == Float64(bound) ||
            throw(ArgumentError("history cache Hα window does not match the plotted definition"))
    end
    expected_restart = hasproperty(run, :restarted) ? run.restarted[i] : false
    point.restarted == expected_restart ||
        throw(ArgumentError("selected restart flag does not match the frozen table"))
    h = rc.hst
    for key in (:time, :t_eddy, :ohm_tot, :visc_tot, :ohm_win, :visc_win)
        hasproperty(h, key) || throw(ArgumentError("history cache is missing hst/$key"))
        length(getproperty(h, key)) == length(h.time) ||
            throw(DimensionMismatch("all cached heating channels must be paired with every history time"))
    end
    result = conv_fraction_statistics(h.time, h.t_eddy,
        h.ohm_tot .+ h.visc_tot, h.ohm_win .+ h.visc_win;
        restarted = point.restarted)
    abs(result.mean_total - run.tot[i]) <= mean_atol &&
        abs(result.mean_window - run.tot_ha[i]) <= mean_atol ||
        throw(ArgumentError("paired history means do not match the selected frozen-table point"))
    if hasproperty(run, :samples)
        result.samples == run.samples[i] ||
            throw(ArgumentError("history sample count does not match the frozen-table window"))
    end
    if hasproperty(run, :window_code)
        all(isapprox.(result.window_code, run.window_code[i]; rtol = 0, atol = 5.1e-6)) ||
            throw(ArgumentError("history code-time window does not match the frozen-table window"))
    end
    return result
end

end # _CONVERGENCE_FRACTION_STATISTICS_LOADED
