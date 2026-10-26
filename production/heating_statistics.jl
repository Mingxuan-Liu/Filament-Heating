# Numeric products shared by the production reducer and cache-only density renderer.
# No snapshot I/O and no plotting decisions here.
if !@isdefined(_HEATING_STATISTICS_LOADED)
const _HEATING_STATISTICS_LOADED = true
const HEATING_CACHE_VERSION = 2
const HEATING_LOG_RANGE = (-35.0, -18.0)  # deliberately wider than the displayed cgs axes
const HEATING_NBINS = 272                # 1/16 dex per bin on each axis
const COLD_ENCLOSED_PROBABILITIES = (0.682689492137, 0.954499736104, 0.997300203937)

# Per-bin sufficient statistics preserve an unbinned fit for any selection of
# histogram bins: actual cell coordinates are never replaced by bin centers.
struct HeatingBinMoments
    mean_x::Matrix{Float64}
    mean_y::Matrix{Float64}
    sxx::Matrix{Float64}
    syy::Matrix{Float64}
    sxy::Matrix{Float64}
    xmin::Matrix{Float64}
    xmax::Matrix{Float64}
end
HeatingBinMoments() = HeatingBinMoments(
    (zeros(HEATING_NBINS, HEATING_NBINS) for _ in 1:5)...,
    fill(Inf, HEATING_NBINS, HEATING_NBINS), fill(-Inf, HEATING_NBINS, HEATING_NBINS))

function accumulate_bin_moments!(b::HeatingBinMoments, i, j, n, x, y)
    dx, dy = x-b.mean_x[i,j], y-b.mean_y[i,j]
    b.mean_x[i,j] += dx/n
    b.mean_y[i,j] += dy/n
    b.sxx[i,j] += dx*(x-b.mean_x[i,j])
    b.syy[i,j] += dy*(y-b.mean_y[i,j])
    b.sxy[i,j] += dx*(y-b.mean_y[i,j])
    b.xmin[i,j] = min(b.xmin[i,j],x)
    b.xmax[i,j] = max(b.xmax[i,j],x)
end

mutable struct HeatingAccumulator
    all::Matrix{Int64}
    cold::Matrix{Int64}
    n_cells::Int64
    n_positive::Int64
    n_cold::Int64
    clipped_all::Int64
    clipped_cold::Int64
    mean_x::Float64
    mean_y::Float64
    sxx::Float64
    syy::Float64
    sxy::Float64
    xmin::Float64
    xmax::Float64
    bins::HeatingBinMoments
end
HeatingAccumulator() = HeatingAccumulator(zeros(Int64, HEATING_NBINS, HEATING_NBINS),
    zeros(Int64, HEATING_NBINS, HEATING_NBINS), 0, 0, 0, 0, 0, 0., 0., 0., 0., 0., Inf, -Inf,
    HeatingBinMoments())

"""Accumulate exact cell counts and an unbinned, equal-cell-weight log-log cold-gas fit."""
function accumulate_heating!(s::HeatingAccumulator, rho, press, ohm, visc,
                             rate_unit::Real, temperature_unit::Real;
                             T_window = (8000.0, 30000.0))
    lo, hi = HEATING_LOG_RANGE
    invbin = HEATING_NBINS / (hi-lo)
    @inbounds for k in eachindex(rho, press, ohm, visc)
        s.n_cells += 1
        o, v = Float64(ohm[k]) * rate_unit, Float64(visc[k]) * rate_unit
        (isfinite(o) && isfinite(v) && o > 0 && v > 0) || continue
        s.n_positive += 1
        x, y = log10(o), log10(v)
        # Same P/rho temperature convention as temperature() and the other diagnostics.
        T = Float64(press[k] / rho[k]) * temperature_unit
        cold = isfinite(T) && rho[k] > 0 && T_window[1] <= T <= T_window[2]
        inside = lo <= x <= hi && lo <= y <= hi
        if inside
            i = clamp(floor(Int, (x-lo)*invbin)+1, 1, HEATING_NBINS)
            j = clamp(floor(Int, (y-lo)*invbin)+1, 1, HEATING_NBINS)
            s.all[i,j] += 1
            if cold
                s.cold[i,j] += 1
                accumulate_bin_moments!(s.bins,i,j,s.cold[i,j],x,y)
            end
        else
            s.clipped_all += 1
            cold && (s.clipped_cold += 1)
        end
        cold || continue
        # Welford covariance: all positive cold cells contribute, even outside
        # histogram/display bounds. No ridge fit, thresholding, or subsampling.
        s.n_cold += 1
        dx, dy = x-s.mean_x, y-s.mean_y
        s.mean_x += dx/s.n_cold
        s.mean_y += dy/s.n_cold
        s.sxx += dx*(x-s.mean_x)
        s.syy += dy*(y-s.mean_y)
        s.sxy += dx*(y-s.mean_y)
        s.xmin = min(s.xmin, x); s.xmax = max(s.xmax, x)
    end
    return s
end

"""
Unbinned OLS restricted to cold histogram bins at or above a fixed density
threshold. Merge their within-bin moments and actual coordinate extrema rather
than fitting bin centers. The selection is defined at histogram-bin resolution.
"""
function heating_core_fit(H, b::HeatingBinMoments; threshold::Real)
    s = HeatingAccumulator()
    for k in eachindex(H)
        nk = H[k]
        (nk > 0 && nk >= threshold) || continue
        n = s.n_cold + nk
        dx, dy = b.mean_x[k]-s.mean_x, b.mean_y[k]-s.mean_y
        w = s.n_cold * (nk / n)
        s.sxx += b.sxx[k] + dx^2*w
        s.syy += b.syy[k] + dy^2*w
        s.sxy += b.sxy[k] + dx*dy*w
        s.mean_x += dx*(nk/n)
        s.mean_y += dy*(nk/n)
        s.n_cold = n
        s.xmin = min(s.xmin,b.xmin[k]); s.xmax = max(s.xmax,b.xmax[k])
    end
    return heating_fit(s)
end

function heating_fit(s::HeatingAccumulator)
    valid = s.n_cold >= 3 && s.sxx > 0 && s.syy > 0
    m = valid ? s.sxy/s.sxx : NaN
    b = valid ? s.mean_y-m*s.mean_x : NaN
    r2 = valid ? clamp(s.sxy^2/(s.sxx*s.syy), 0., 1.) : NaN
    rms = valid ? sqrt(max(0., s.syy-s.sxy^2/s.sxx)/s.n_cold) : NaN
    return (; slope=m, intercept=b, r2, rms_dex=rms, n=s.n_cold,
             xmin=s.xmin, xmax=s.xmax, pivot_x=s.mean_x, pivot_y=s.mean_y)
end

"""
Highest-density thresholds enclosing the requested fractions of cold cells in
uniform log-log bins. Levels describe probability content, not uncertainty on
the fit and not 2-D Gaussian-radius ellipses. Tied bins may exceed the target;
report their achieved fractions. No smoothing is applied to counts.
"""
function cold_contour_levels(H; total=sum(H), probabilities=COLD_ENCLOSED_PROBABILITIES)
    total > 0 || error("No positive cold cells for the Halpha contours.")
    vals = sort!(Float64[h for h in H if h > 0]; rev=true)
    isempty(vals) && error("No cold cells inside the correlation histogram.")
    cumulative = cumsum(vals)
    levels, enclosed = Float64[], Float64[]
    for p in probabilities
        0 < p < 1 || throw(ArgumentError("Contour probabilities must lie in (0,1)."))
        i = searchsortedfirst(cumulative, p*total)
        i <= length(vals) || error("Histogram clips too many cold cells for the requested $(100p)% contour; widen HEATING_LOG_RANGE and re-reduce.")
        level = vals[i]
        push!(levels, level)
        push!(enclosed, sum(h for h in vals if h >= level)/total)
    end
    return (; levels, enclosed)
end
end
