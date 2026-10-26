# Slice-only magnetic line integral convolution (LIC); no simulation I/O or Makie.
# Symmetric noise convolution along local streamlines, following Cabral & Leedom:
# https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Cabral99.pdf
using Random: MersenneTwister
using Statistics: mean, std

if !@isdefined(_MAGNETIC_LIC_LOADED)
const _MAGNETIC_LIC_LOADED = true

@inline _lic_lerp(a, b, f) = f == 0 ? a : (f == 1 ? b : (1-f)*a + f*b)

# Bilinear interpolation in cell-centre index coordinates. Non-periodic traces
# stop at the outer centres; periodic traces interpolate across the seam.
@inline function _lic_sample(a, x, y, periodic)
    nx, ny = size(a)
    if periodic[1]
        x = mod(x - 1, nx) + 1
    elseif !(1 <= x <= nx)
        return NaN
    end
    if periodic[2]
        y = mod(y - 1, ny) + 1
    elseif !(1 <= y <= ny)
        return NaN
    end
    i, j = floor(Int, x), floor(Int, y)
    ip = i == nx ? (periodic[1] ? 1 : nx) : i + 1
    jp = j == ny ? (periodic[2] ? 1 : ny) : j + 1
    fx, fy = x - i, y - j
    @inbounds return _lic_lerp(_lic_lerp(a[i,j], a[ip,j], fx),
                              _lic_lerp(a[i,jp], a[ip,jp], fx), fy)
end

function _lic_spacing(x)
    length(x) >= 2 || throw(ArgumentError("LIC needs at least two cell centres per axis"))
    dx = (last(x) - first(x)) / (length(x) - 1)
    isfinite(dx) && dx > 0 || throw(ArgumentError("LIC coordinates must increase"))
    all(d -> isapprox(d, dx; rtol = 1e-5, atol = 1e-10*dx), diff(x)) ||
        throw(ArgumentError("LIC requires a uniform grid"))
    return Float64(dx)
end

"""
    magnetic_lic(x1, x2, b1, b2; periodic=(false,false), max_pixels=512,
                 half_length=16, step=0.5, seed=20260921, noise=nothing)

LIC texture for the **in-plane** field, with arrays indexed `[x1, x2]` just as
Makie heatmaps and Athena readers are. No transpose or vertical image flip.
Integrates in both directions with midpoint (RK2) steps and a cosine window.
`half_length` and `step` are in units of the smaller texture-pixel spacing;
physical spacings are used so rectangular cells do not distort directions.

Only the display field is resampled, to at most `max_pixels` per axis. A local
seeded RNG keeps the noise reproducible across snapshots without changing the
simulation/analysis RNG. Null/non-finite vectors terminate traces and produce
transparent (`NaN`) pixels, rather than implying a direction. LIC has no arrow
polarity or field-strength meaning. Returns `(; x1, x2, texture, valid)`.
`noise` optionally supplies the texture-grid input for numerical validation.
"""
function magnetic_lic(x1, x2, b1::AbstractMatrix, b2::AbstractMatrix;
                      periodic::Tuple{Bool,Bool} = (false, false),
                      max_pixels::Int = 512, half_length::Real = 16,
                      step::Real = 0.5, seed::Integer = 20260921, noise = nothing)
    size(b1) == size(b2) == (length(x1), length(x2)) ||
        throw(DimensionMismatch("LIC fields must match the x1/x2 cell centres"))
    max_pixels >= 2 || throw(ArgumentError("max_pixels must be at least 2"))
    isfinite(step) && 0 < step <= 1 || throw(ArgumentError("LIC step must be in (0, 1]"))
    isfinite(half_length) && half_length >= step ||
        throw(ArgumentError("LIC half_length must be finite and at least one step"))
    dx, dy = _lic_spacing(x1), _lic_spacing(x2)
    nx, ny = min(length(x1), max_pixels), min(length(x2), max_pixels)
    sx, sy = length(x1)/nx, length(x2)/ny
    hx, hy = sx*dx, sy*dy
    xs = first(x1) .- dx/2 .+ ((1:nx) .- 0.5) .* hx
    ys = first(x2) .- dy/2 .+ ((1:ny) .- 0.5) .* hy
    bx, by = Matrix{Float64}(undef, nx, ny), Matrix{Float64}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        xi, yj = 0.5 + (i-0.5)*sx, 0.5 + (j-0.5)*sy
        bx[i,j] = _lic_sample(b1, xi, yj, periodic)
        by[i,j] = _lic_sample(b2, xi, yj, periodic)
    end
    magnitudes = hypot.(bx, by)
    finite_magnitudes = filter(isfinite, vec(magnitudes))
    floor_b = isempty(finite_magnitudes) ? 0.0 : maximum(finite_magnitudes)*1e-12
    valid = isfinite.(magnitudes) .& (magnitudes .> floor_b)
    result = fill(NaN, nx, ny)
    any(valid) || return (x1 = xs, x2 = ys, texture = result, valid = valid)

    white = noise === nothing ? rand(MersenneTwister(seed), nx, ny) : Float64.(noise)
    size(white) == (nx, ny) || throw(DimensionMismatch("LIC noise must match the texture grid"))
    all(isfinite, white) || throw(ArgumentError("LIC noise must be finite"))
    ds = Float64(step) * min(hx, hy)
    nsteps = floor(Int, half_length / step)
    weights = [0.5*(1 + cospi(k*step/half_length)) for k in 1:nsteps]
    function direction(x, y)
        u, v = _lic_sample(bx, x, y, periodic), _lic_sample(by, x, y, periodic)
        m = hypot(u, v)
        isfinite(m) && m > floor_b || return (NaN, NaN)
        # Physical unit vector -> texture-index displacement for this arclength.
        return (ds*u/(m*hx), ds*v/(m*hy))
    end
    for j in 1:ny, i in 1:nx
        valid[i,j] || continue
        total, weight = white[i,j], 1.0
        for sign in (-1, 1)
            x, y = Float64(i), Float64(j)
            for w in weights
                ux, uy = direction(x, y)
                isfinite(ux) && isfinite(uy) || break
                vx, vy = direction(x + sign*ux/2, y + sign*uy/2)
                isfinite(vx) && isfinite(vy) || break
                xn, yn = x + sign*vx, y + sign*vy
                # Do not smear across nulls or missing vectors.
                tx, ty = direction(xn, yn)
                isfinite(tx) && isfinite(ty) || break
                value = _lic_sample(white, xn, yn, periodic)
                isfinite(value) || break
                total += w*value
                weight += w
                x, y = xn, yn
            end
        end
        result[i,j] = total/weight
    end
    # Contrast affects the texture only; β data and its colorbar are untouched.
    values = result[valid]
    μ, σ = mean(values), length(values) > 1 ? std(values) : 0.0
    result[valid] .= σ > 0 ? clamp.((values .- μ) ./ (6σ) .+ 0.5, 0, 1) : 0.5
    return (x1 = xs, x2 = ys, texture = result, valid = valid)
end

end # include guard
