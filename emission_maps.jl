# Line-of-sight projection and Gaussian beam matching.
# The emissivity eps is 4*pi-integrated power per volume [erg cm^-3 s^-1].
# Its line integral sum(eps * dl) is emitted power per area [erg s^-1 cm^-2].
# Multiply by CM_PER_KPC^2 for luminosity surface density [erg s^-1 kpc^-2],
# or divide by 4*pi for isotropic intensity [erg s^-1 cm^-2 sr^-1].
#
# Input fields have Julia axes (x1,x2,x3). Projection along :x, :y, or :z
# returns arrays indexed (y,z), (x,z), or (x,y), respectively.

using Printf
using Statistics
using HDF5
# Qualify HDF5.attributes because Makie exports the same name.

if !@isdefined(_EMISSIVITY_LOADED)
    include("emissivity.jl")
    const _EMISSIVITY_LOADED = true
end

const AXIS_DIM = Dict(:x => 1, :y => 2, :z => 3)
const AXIS_LABELS = Dict(:x => ("y", "z"), :y => ("x", "z"), :z => ("x", "y"))

# projection

"""
    project_sum(field, axis) -> Matrix{Float64}

Sum a 3-D field along `axis` (`:x`, `:y` or `:z`), returning the 2-D map with
the surviving dimensions in their original order (see the axis conventions at
the top of this file).

This is the raw cell sum — no `dl`, no unit conversion — so it can be reused for
column densities and tracer columns, not just emissivity.
"""
function project_sum(field::AbstractArray{<:Real,3}, axis::Symbol)
    d = get(AXIS_DIM, axis) do
        error("Unknown projection axis :$axis (expected :x, :y or :z)")
    end
    return dropdims(sum(Float64, field; dims = d); dims = d)
end

"""
    surface_brightness(eps, axis, dl_cgs) -> NamedTuple

Line-of-sight integral of an emissivity field.

Arguments
- `eps`    : emissivity [erg cm^-3 s^-1], shape `(nx1, nx2, nx3)`
- `axis`   : `:x`, `:y` or `:z`
- `dl_cgs` : cell length along `axis` in cm (`dx_code * L_unit_cgs`)

Returns `(raw, kpc2, per_sr)`:
- `raw`    : erg s^-1 cm^-2                 (4*pi-integrated, per box-face area)
- `kpc2`   : erg s^-1 kpc^-2                (Olivares / Sun convention)
- `per_sr` : erg s^-1 cm^-2 sr^-1           (`raw / 4pi`)

All three are the SAME map times constants, so downstream statistics may use
whichever is convenient; only `kpc2` is meaningful to compare with the observed
relation.
"""
function surface_brightness(eps::AbstractArray{<:Real,3}, axis::Symbol, dl_cgs::Real)
    raw = project_sum(eps, axis) .* Float64(dl_cgs)
    return (raw = raw,
            kpc2 = raw .* (CM_PER_KPC^2),
            per_sr = raw ./ (4π))
end

"""
    line_element_cgs(params, axis, L_unit_cgs) -> Float64

Cell length along `axis` in cm. Reads the code-unit spacing from
`SimulationParameters` (`dx1`/`dx2`/`dx3`) so a non-cubic box is handled
correctly rather than assumed away.
"""
function line_element_cgs(params, axis::Symbol, L_unit_cgs::Real)
    dx = axis === :x ? params.dx1 : axis === :y ? params.dx2 : axis === :z ? params.dx3 :
         error("Unknown projection axis :$axis")
    return dx * Float64(L_unit_cgs)
end

"""
    cell_volume_cgs(params, L_unit_cgs) -> Float64

Volume of one cell in cm^3 — the `dV` in the `sum SB dA == sum eps dV`
conservation check.
"""
cell_volume_cgs(params, L_unit_cgs::Real) =
    params.dx1 * params.dx2 * params.dx3 * Float64(L_unit_cgs)^3

"""
    pixel_area_cgs(params, axis, L_unit_cgs) -> Float64

Area of one map pixel in cm^2 for a projection along `axis`.
"""
function pixel_area_cgs(params, axis::Symbol, L_unit_cgs::Real)
    a, b = axis === :x ? (params.dx2, params.dx3) :
           axis === :y ? (params.dx1, params.dx3) :
           axis === :z ? (params.dx1, params.dx2) :
           error("Unknown projection axis :$axis")
    return a * b * Float64(L_unit_cgs)^2
end

"""
    projection_axes(cfg) -> Vector{Symbol}

Axes to project along, from `[maps] axes`. Enforces the §B1 requirement that at
least the field-parallel axis (`:z`, since `theta_B = 0`) and one perpendicular
axis are always produced.
"""
function projection_axes(cfg::EmissionConfig)
    ax = Symbol.(cfg["maps"]["axes"])
    all(a -> haskey(AXIS_DIM, a), ax) || error("[maps] axes must be a subset of x, y, z; got $ax")
    :z in ax || error("[maps] axes must include \"z\" (the initial B direction) — " *
                      "field-aligned vs transverse lines of sight is a physical result, not an option.")
    any(a -> a in (:x, :y), ax) || error("[maps] axes must include at least one of \"x\"/\"y\" " *
                                         "(a line of sight perpendicular to B).")
    return ax
end

# beam matching (periodic Gaussian smoothing)

"""
    gaussian_kernel_periodic(sigma_px, n) -> Vector{Float64}

1-D circular Gaussian kernel of width `sigma_px` cells for a periodic axis of
length `n`, returned in "wrapped" order: `k[1]` is the zero-offset weight,
`k[1+j]` the weight at offset `+j`, and `k[n+1-j]` the weight at offset `-j`.

Every lattice offset is included and the periodic images are summed exactly (the
`WRAP` loop), then the kernel is normalised to `sum == 1`. That normalisation is
what makes the smoothing conserve flux to round-off, and the pure-offset
construction is what makes it commute exactly with a circular shift.

`sigma_px <= 0` returns the identity kernel.
"""
function gaussian_kernel_periodic(sigma_px::Real, n::Integer)
    n >= 1 || error("gaussian_kernel_periodic: n must be positive")
    k = zeros(Float64, n)
    if sigma_px <= 0
        k[1] = 1.0
        return k
    end
    σ = Float64(sigma_px)
    # Sum enough periodic images that the truncated tail is < 1e-18 of the peak.
    nwrap = max(1, ceil(Int, (8σ + n) / n))
    @inbounds for j in 0:(n - 1)
        s = 0.0
        for m in -nwrap:nwrap
            d = j + m * n
            s += exp(-0.5 * (d / σ)^2)
        end
        k[j + 1] = s
    end
    k ./= sum(k)
    return k
end

"""
circular_convolve1(A, k, dim) -> Matrix{Float64}

Convolve a 2-D array along dim using the wrapped kernel k.
Direct periodic sums conserve a normalized kernel's total to roundoff.
"""
function circular_convolve1(A::AbstractMatrix{<:Real}, k::AbstractVector{Float64}, dim::Integer)
    n = size(A, dim)
    length(k) == n || error("circular_convolve1: kernel length $(length(k)) != axis length $n")
    nz = findall(!iszero, k)                       # skip the (many) negligible offsets
    out = zeros(Float64, size(A))
    if dim == 1
        @inbounds for j in axes(A, 2), idx in nz
            w = k[idx]
            off = idx - 1
            for i in 1:n
                out[i, j] += w * A[mod1(i - off, n), j]
            end
        end
    elseif dim == 2
        @inbounds for idx in nz
            w = k[idx]
            off = idx - 1
            for j in 1:n, i in axes(A, 1)
                out[i, j] += w * A[i, mod1(j - off, n)]
            end
        end
    else
        error("circular_convolve1: dim must be 1 or 2")
    end
    return out
end

"""
    smooth_beam(map2d, sigma_px) -> Matrix{Float64}

Isotropic periodic Gaussian beam of width `sigma_px` cells applied to a 2-D map.

Separable: one 1-D circular convolution per axis. `sigma_px == 0` returns a copy
(the "no beam" entry of the beam list is a real, valid case).

Properties, all exercised by test/test_maps.jl:
- flux conserving: `sum(smooth_beam(M, s)) == sum(M)` to round-off
- commutes with `circshift`
- second moment of the impulse response equals `sigma_px^2`
"""
function smooth_beam(map2d::AbstractMatrix{<:Real}, sigma_px::Real)
    sigma_px <= 0 && return Array{Float64}(map2d)
    k1 = gaussian_kernel_periodic(sigma_px, size(map2d, 1))
    k2 = gaussian_kernel_periodic(sigma_px, size(map2d, 2))
    return circular_convolve1(circular_convolve1(map2d, k1, 1), k2, 2)
end

"""
    beam_sigmas(cfg) -> Vector{Float64}

Beam widths in cells, from `[maps] beam_sigma_dx`.
"""
beam_sigmas(cfg::EmissionConfig) = Float64.(cfg["maps"]["beam_sigma_dx"])

# Map products: build, write, read

"""
    build_maps(eps, params, cfg; axes=projection_axes(cfg)) -> Dict{Symbol,NamedTuple}

Project one emissivity cube along every requested axis.

Returns `axis => (raw, kpc2, per_sr, dl_cgs, pixel_area_cgs)`.
"""
function build_maps(eps::AbstractArray{<:Real,3}, params, cfg::EmissionConfig;
                    axes::AbstractVector{Symbol} = projection_axes(cfg))
    L = Float64(cfg["units"]["L_unit_cgs"])
    out = Dict{Symbol,NamedTuple}()
    for ax in axes
        dl = line_element_cgs(params, ax, L)
        sb = surface_brightness(eps, ax, dl)
        out[ax] = (raw = sb.raw, kpc2 = sb.kpc2, per_sr = sb.per_sr,
                   dl_cgs = dl, pixel_area_cgs = pixel_area_cgs(params, ax, L))
    end
    return out
end

"""
    map_output_path(cfg, job_name, snapshot_index, quantity; prescription, repo) -> String

`results/emission/<job>/maps/<quantity>_<prescription>_<index>.h5`. Reduced
products only — raw simulation output is never written near.

**The prescription is part of the path, not just an attribute.** The §D4
sensitivity matrix reruns the whole pipeline under `schure_fi` and `ionized`,
and `--prescription` deliberately does NOT change the config hash (it is a
runtime choice, not a configuration edit). If the two variants shared a path
they would silently overwrite each other, and `is_up_to_date` — which compares
only mtimes and the config hash — would happily hand back the wrong one.
The X-ray table does not depend on the prescription, but its products are named
the same way so a matrix run keeps one self-consistent directory per case.
"""
function map_output_path(cfg::EmissionConfig, job_name::AbstractString,
                         snapshot_index::Integer, quantity::AbstractString;
                         prescription::AbstractString,
                         repo::AbstractString = dirname(cfg.path))
    dir = joinpath(repo, String(cfg["output"]["root"]), String(job_name), "maps")
    return joinpath(dir, @sprintf("%s_%s_%05d.h5", quantity, prescription, snapshot_index))
end

"""
    write_maps(path, maps, cfg; attrs...) -> path

Write one `(snapshot, quantity)` HDF5: a group per axis holding `SB_kpc2`,
`SB_per_sr` and `SB_raw`, plus provenance attributes on the file root.

Attributes always written: `config_hash`, `L_unit_cgs`, `L_unit_status`,
`units_*`. Anything else passed through `attrs` (time, quantity, prescription,
table paths, …) is written verbatim, so a map file is self-describing.
"""
function write_maps(path::AbstractString, maps::Dict{Symbol,<:NamedTuple},
                    cfg::EmissionConfig; attrs...)
    mkpath(dirname(path))
    # Write to a sibling temporary file and rename only after all groups exist.
    # This prevents a partial file with valid-looking attributes from being reused.
    tmp = path * ".partial"
    h5open(tmp, "w") do f
        HDF5.attributes(f)["config_hash"] = cfg.hash
        HDF5.attributes(f)["L_unit_cgs"] = Float64(cfg["units"]["L_unit_cgs"])
        HDF5.attributes(f)["L_unit_status"] = String(cfg["units"]["L_unit_status"])
        HDF5.attributes(f)["L_unit_provenance"] = String(cfg["units"]["L_unit_provenance"])
        HDF5.attributes(f)["units_SB_kpc2"] = "erg s^-1 kpc^-2"
        HDF5.attributes(f)["units_SB_per_sr"] = "erg s^-1 cm^-2 sr^-1"
        HDF5.attributes(f)["units_SB_raw"] = "erg s^-1 cm^-2 (4pi-integrated, per box-face area)"
        # Which axes this file actually holds, so `is_up_to_date` can refuse a
        # product that is complete but narrower than the current request.
        HDF5.attributes(f)["axes"] = sort(String.(collect(keys(maps))))
        for (k, v) in pairs(attrs)
            HDF5.attributes(f)[String(k)] = v isa Symbol ? String(v) : v
        end
        for (ax, m) in sort(collect(maps), by = first)
            g = create_group(f, String(ax))
            g["SB_kpc2"] = m.kpc2
            g["SB_per_sr"] = m.per_sr
            g["SB_raw"] = m.raw
            HDF5.attributes(g)["axis"] = String(ax)
            HDF5.attributes(g)["dl_cgs"] = m.dl_cgs
            HDF5.attributes(g)["pixel_area_cgs"] = m.pixel_area_cgs
            HDF5.attributes(g)["dim1"], HDF5.attributes(g)["dim2"] = AXIS_LABELS[ax]
        end
    end
    mv(tmp, path; force = true)
    return path
end

"""
    read_maps(path) -> (maps, attrs)

Inverse of [`write_maps`](@ref): `maps[axis] = (kpc2, per_sr, raw, dl_cgs,
pixel_area_cgs)` and the root attribute dictionary.
"""
function read_maps(path::AbstractString)
    maps = Dict{Symbol,NamedTuple}()
    attrs = Dict{String,Any}()
    h5open(path, "r") do f
        for k in keys(HDF5.attributes(f))
            attrs[k] = read_attribute(f, k)
        end
        for name in keys(f)
            g = f[name]
            g isa HDF5.Group || continue
            maps[Symbol(name)] = (kpc2 = read(g["SB_kpc2"]),
                                  per_sr = read(g["SB_per_sr"]),
                                  raw = read(g["SB_raw"]),
                                  dl_cgs = read_attribute(g, "dl_cgs"),
                                  pixel_area_cgs = read_attribute(g, "pixel_area_cgs"))
        end
    end
    return maps, attrs
end

"""
is_up_to_date(out_path, input_paths, cfg; axes=nothing) -> Bool

Require an existing output newer than every input, a matching config hash,
and all requested axes. The force setting always returns false. Axis checks
are separate because a CLI axis override does not change the config hash.
"""
function is_up_to_date(out_path::AbstractString, input_paths, cfg::EmissionConfig;
                       axes = nothing)
    get(cfg["output"], "force", false) === true && return false
    isfile(out_path) || return false
    tout = mtime(out_path)
    for p in input_paths
        (isfile(p) && mtime(p) <= tout) || return false
    end
    try
        h5open(out_path, "r") do f
            haskey(HDF5.attributes(f), "config_hash") || return false
            read_attribute(f, "config_hash") == cfg.hash || return false
            axes === nothing && return true
            have = Set(String.(keys(f)))
            return all(a -> String(a) in have, axes)
        end
    catch
        return false          # unreadable / truncated output: redo it
    end
end
