# smoothie.jl
# Collection of helper functions for interpolating and smoothing data from the simulation.

using DataInterpolations

"""
    smooth_spectrum(kn, Ek; n_pts=256)

Interpolate a spectrum onto a finer log-spaced grid using a cubic spline
that passes through every data point. Interpolation is performed in log-log
space to respect the power-law character of the data.

Bins with `Ek ≤ 0` are dropped before fitting.
"""
function smooth_spectrum(kn::AbstractVector, Ek::AbstractVector; n_pts::Int=128)
    mask   = Ek .> 0           # Drop bins with Ek ≤ 0
    log_kn = log10.(kn[mask])  # Log-spaced wavenumbers
    log_Ek = log10.(Ek[mask])  # Log-spaced energy

    n_valid = length(log_kn)
    if n_valid < 3
        return kn[mask], Ek[mask]
    end

    cs = CubicSpline(log_Ek, log_kn)   # CubicSpline(u, t): u = values, t = knots

    log_kn_fine = range(log_kn[begin], log_kn[end]; length=n_pts)
    kn_fine     = 10 .^ collect(log_kn_fine)  # Linearly-spaced wavenumbers
    Ek_fine     = 10 .^ cs.(log_kn_fine)      # Linearly-spaced energy

    return kn_fine, Ek_fine
end