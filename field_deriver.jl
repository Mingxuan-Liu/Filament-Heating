# field_deriver.jl
# Calculate derived quantities from athdf output

using FFTW
using Statistics  # `median` for the :median aggregator in `avg_beta`

if !@isdefined(_MACHINE_LOADED)
    include("machine.jl")   # MACHINE, on_cluster(), machine_summary()
    const _MACHINE_LOADED = true
end

# Cache FFTW.MEASURE plans by grid shape and FFTW thread count.
# Plan creation is protected by a lock; warm plans before parallel execution.
# Real transforms retain the Hermitian half-spectrum to reduce memory.
# Spectral shell sums restore omitted modes with Hermitian multiplicities.
const _FFT_PLAN_CACHE   = Dict{NTuple{4,Int},Any}()  # complex plan_fft  (general utility; unused by the pipeline)
const _RFFT_PLAN_CACHE  = Dict{NTuple{4,Int},Any}()  # real    plan_rfft  (forward)
const _IRFFT_PLAN_CACHE = Dict{NTuple{4,Int},Any}()  # real    plan_irfft (inverse)
const _FFT_PLAN_LOCK  = ReentrantLock()

"""
    get_fft_plan(nx1, nx2, nx3)

Return a cached **complex** forward-FFT plan (`plan_fft`) for an `(nx1, nx2, nx3)`
`Float64` grid, built once with `FFTW.MEASURE`. The cache is keyed by grid shape
**and** the current `FFTW.get_num_threads()`, because FFTW bakes the thread count
into the plan at creation — so callers must `FFTW.set_num_threads(n)` *before*
warming/using the plan to get an `n`-threaded plan. Thread-safe: concurrent
callers serialise on plan creation, then share the resulting plan (plan execution
is itself thread-safe and reentrant). General utility for code needing the signed
full spectrum; the pipeline's spectra and correlations use the real plans instead.
"""
function get_fft_plan(nx1::Integer, nx2::Integer, nx3::Integer)
    key = (Int(nx1), Int(nx2), Int(nx3), FFTW.get_num_threads())
    lock(_FFT_PLAN_LOCK) do
        get!(() -> plan_fft(zeros(Float64, key[1], key[2], key[3]); flags = FFTW.MEASURE),
             _FFT_PLAN_CACHE, key)
    end
end

"""
    get_rfft_plan(nx1, nx2, nx3)

Return a cached **real** forward-FFT plan (`plan_rfft`) for an `(nx1, nx2, nx3)`
`Float64` grid, built once with `FFTW.MEASURE`. Output shape is the Hermitian
half-spectrum `(nx1÷2+1, nx2, nx3)`. Same keying/thread/locking semantics as
[`get_fft_plan`](@ref). This is the plan the turbulence power spectra use.
"""
function get_rfft_plan(nx1::Integer, nx2::Integer, nx3::Integer)
    key = (Int(nx1), Int(nx2), Int(nx3), FFTW.get_num_threads())
    lock(_FFT_PLAN_LOCK) do
        get!(() -> plan_rfft(zeros(Float64, key[1], key[2], key[3]); flags = FFTW.MEASURE),
             _RFFT_PLAN_CACHE, key)
    end
end

"""
    get_irfft_plan(nx1, nx2, nx3)

Return a cached **inverse** real-FFT plan (`plan_irfft`, normalized — includes the
`1/N`) mapping a Hermitian half-spectrum `(nx1÷2+1, nx2, nx3)` `ComplexF64` array
back to a real `(nx1, nx2, nx3)` array. Same keying/thread/locking as
[`get_rfft_plan`](@ref). Used with `get_rfft_plan` for real-field correlations
(`spatial_cross_correlation`) via the correlation theorem. NOTE: like all FFTW
c2r transforms, executing this plan **overwrites its input** — only pass it fresh
temporaries, never an array you still need.
"""
function get_irfft_plan(nx1::Integer, nx2::Integer, nx3::Integer)
    key = (Int(nx1), Int(nx2), Int(nx3), FFTW.get_num_threads())
    lock(_FFT_PLAN_LOCK) do
        get!(() -> plan_irfft(zeros(ComplexF64, key[1] ÷ 2 + 1, key[2], key[3]),
                              key[1]; flags = FFTW.MEASURE),
             _IRFFT_PLAN_CACHE, key)
    end
end

"""
    warm_fft_plan(nx1, nx2, nx3)

Pre-build (and cache) the **real** spectrum plan (`get_rfft_plan`) on the calling
thread. Call before a parallel spectrum region so the expensive `FFTW.MEASURE`
planning happens once, serially, and every task hits the cache. (All callers of
this helper compute power spectra via `turb_spectrum`, which uses the real plan.)
"""
warm_fft_plan(nx1::Integer, nx2::Integer, nx3::Integer) = (get_rfft_plan(nx1, nx2, nx3); nothing)

# Parallel-analysis helpers (shared by diagnosis / evolution / skin / compare)
using LinearAlgebra: BLAS

"""
safe_ntasks(bytes_per_task; mem_fraction=0.7, reserved=0,
                cap=Threads.nthreads(), what="task")

Limit concurrent tasks to fit mem_fraction * Sys.total_memory() - reserved.
Pass resident array bytes as reserved. Total memory avoids treating reclaimable
page cache as unavailable RAM. The result lies in [1, cap]; if even one task
exceeds the budget, return 1 with a warning. This is a scheduling estimate,
not a guarantee that the operation fits memory.
"""
function safe_ntasks(bytes_per_task::Real; mem_fraction::Real = 0.7,
                     reserved::Real = 0, cap::Integer = Threads.nthreads(),
                     what::AbstractString = "task")
    (bytes_per_task <= 0 || cap <= 1) && return max(1, Int(cap))
    budget = mem_fraction * Sys.total_memory() - reserved
    n = floor(Int, budget / bytes_per_task)
    if n < 1
        # No smaller task count is available; warn that one task exceeds the budget.
        gib(x) = round(x / 2^30; digits = 1)
        @warn "safe_ntasks: one $what ($(gib(bytes_per_task)) GiB) exceeds the free " *
              "budget ($(gib(budget)) GiB = $(mem_fraction)·$(gib(Sys.total_memory())) GiB total " *
              "− $(gib(reserved)) GiB resident); running 1 anyway, which may OOM."
    end
    return clamp(n, 1, Int(cap))
end

"""
    resident_bytes(snapshots_data)

Total bytes of the array fields currently held in memory across all loaded
snapshots. Feed to `safe_ntasks(...; reserved = resident_bytes(snapshots_data))`
so the concurrency cap leaves room for the resident data alongside the transient
per-task temporaries.
"""
function resident_bytes(snapshots_data)
    total = 0
    for snap in snapshots_data
        for v in values(snap.data)
            v isa AbstractArray && (total += sizeof(v))
        end
    end
    return total
end

"""
    configure_blas_threads()

Pin BLAS to one thread so it does not oversubscribe against Julia's worker
threads inside the parallel analysis loops. Call once at script start.
"""
configure_blas_threads() = BLAS.set_num_threads(1)

using ThreadPinning: pinthreads

"""
configure_runtime(; pin=true)

Set BLAS and FFTW to one thread to avoid nested parallelism and the observed
large-grid threaded FFTW crashes. Optionally pin Julia workers on Linux.
Print the detected machine and data root for provenance.
"""
function configure_runtime(; pin::Bool = true)
    configure_blas_threads()
    # Apply the known-safe FFT policy to skin/correlation drivers too, before planning.
    FFTW.set_num_threads(1)
    pinned = false
    if pin && Sys.islinux() && Threads.nthreads() > 1
        try
            pinthreads(:cores)
            pinned = true
        catch err
            @warn "Thread pinning failed (continuing unpinned)" exception = err
        end
    end
    println(machine_summary())
    println("Runtime: $(Threads.nthreads()) Julia thread(s), BLAS/FFTW threads = 1" *
            (pinned ? ", threads pinned to :cores" : ""))
    return nothing
end

# Load bundled fonts by path for consistent rendering across machines.
# MathTeXEngine supplies its own Computer Modern math fonts.
const _FONT_DIR             = joinpath(@__DIR__, "fonts")
const FONT_SERIF            = joinpath(_FONT_DIR, "STIXTwoText-Regular.otf")
const FONT_SERIF_BOLD       = joinpath(_FONT_DIR, "STIXTwoText-Bold.otf")
const FONT_SERIF_ITALIC     = joinpath(_FONT_DIR, "STIXTwoText-Italic.otf")
const FONT_SERIF_BOLDITALIC = joinpath(_FONT_DIR, "STIXTwoText-BoldItalic.otf")
const FONT_MONO             = joinpath(_FONT_DIR, "TeXGyreCursor-Regular.otf")
# Weighted set for a figure's `fonts = SERIF_FONTS` keyword (real bold/italic).
const SERIF_FONTS = (; regular = FONT_SERIF, bold = FONT_SERIF_BOLD,
                       italic = FONT_SERIF_ITALIC, bold_italic = FONT_SERIF_BOLDITALIC)

"""
    temperature(rho::AbstractArray, press::AbstractArray)

Calculate the temperature from the density and pressure using the ideal gas law.
In Athena++ code units, T = P / ρ.

# Arguments
- `rho`: Density [code units]
- `press`: Gas pressure [code units]

# Returns
- `Array`: Temperature [code units]
"""
function temperature(rho::AbstractArray, press::AbstractArray)
    # Athena++ EOS assumes ideal gas law: P = ρ * T (in code units)
    return press ./ rho
end

"""
    sonic_mach(gamma::Real, vel::AbstractArray, rho::AbstractArray, press::AbstractArray)

Calculate the sonic Mach number from gas velocity and sound speed of ideal gas (c_s = sqrt(γ * P / ρ)).

# Arguments
- `gamma`: Adiabatic index (5/3 for ideal gas)
- `vel`: Gas speed magnitude [code units]
- `rho`: Density [code units]
- `press`: Gas pressure [code units]

# Returns
- `Array`: Sonic Mach number [dimensionless]
"""
function sonic_mach(gamma::Real, vel::AbstractArray, rho::AbstractArray, press::AbstractArray)
    c_s = sqrt.(gamma .* press ./ rho)
    return vel ./ c_s
end

"""
    magnetic_pressure(Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray)

Calculate the magnetic pressure.

# Arguments
- `Bx`, `By`, `Bz`: Magnetic field components [code units]

# Returns
- `Array`: Magnetic pressure [code units] (P_mag = 0.5 * B²)
"""
function magnetic_pressure(Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray)
    # P_mag = B² / 2 (in code units where μ₀ = 1)
    return 0.5 .* (Bx.^2 .+ By.^2 .+ Bz.^2)
end

"""
    magnetic_field_magnitude(Bx, By, Bz)

Cell-wise field strength ``|\\mathbf{B}| = \\sqrt{B_x^2+B_y^2+B_z^2}`` [code units].

Written as ONE fused broadcast, so a full snapshot costs a single output array (no
intermediate `B²` temporary) — this is called on 1024³ fields.

# Arguments
- `Bx`, `By`, `Bz`: Cell-centred magnetic field components [code units]

# Returns
- `Array`: ``|\\mathbf{B}|`` [code units], same shape and element type as the inputs.
"""
magnetic_field_magnitude(Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray) =
    @. sqrt(Bx^2 + By^2 + Bz^2)

"""
    alfven_speed(rho, Bx, By, Bz)

Cell-wise Alfvén speed ``v_A = |\\mathbf{B}|/\\sqrt{\\rho}`` [code units, μ₀ = 1] — the
per-cell field underlying the temperature-binned [`avg_valfven`](@ref), for phase
diagrams and maps that need it cell by cell rather than conditionally averaged.

Evaluated as the single fused broadcast ``\\sqrt{B^2/\\rho}`` (one allocation, and no
intermediate ``|\\mathbf{B}|`` array).

# Arguments
- `rho`: Mass density [code units]
- `Bx`, `By`, `Bz`: Cell-centred magnetic field components [code units]

# Returns
- `Array`: ``v_A`` [code units], same shape and element type as the inputs.
"""
alfven_speed(rho::AbstractArray, Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray) =
    @. sqrt((Bx^2 + By^2 + Bz^2) / rho)

"""
    turbulent_pressure(rho, v1, v2, v3)

Calculate the isotropic turbulent (ram) pressure from the velocity field.

# Arguments
- `rho`: Mass density [code units]
- `v1`, `v2`, `v3`: Velocity components [code units]

# Returns
- `Array`: Turbulent pressure [code units] (P_turb = ρ|v|² / 3)

The isotropic turbulent pressure is the diagonal (isotropic) part of the Reynolds
stress, ``P_{\\mathrm{turb}} = \\tfrac{1}{3}\\rho |\\mathbf{v}|^2`` — the kinetic analogue
of the thermal pressure ``P = nkT``.  No mean-velocity subtraction is applied: the OU
driver removes the net momentum each step, so the bulk velocity is ≈ 0 and δv ≈ v (matching
the raw-velocity convention of `avg_vrms`/`avg_Ms`).  Per cell this equals ⅔ of the kinetic
energy density; it acquires the meaning of a *pressure* only once averaged (see `avg_turb_pressure`).
"""
function turbulent_pressure(rho::AbstractArray, v1::AbstractArray, v2::AbstractArray, v3::AbstractArray)
    # P_turb = ρ |v|² / 3 (isotropic part of the Reynolds stress)
    return (1.0 / 3.0) .* rho .* (v1.^2 .+ v2.^2 .+ v3.^2)
end

"""
    plasma_beta(press::AbstractArray, Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray)

Calculate the plasma beta from the pressure and magnetic field.

# Arguments
- `press`: Gas pressure [code units]
- `Bx`, `By`, `Bz`: Magnetic field components [code units]

# Returns
- `Array`: Plasma beta [dimensionless] (β = P_gas / P_mag)
"""
function plasma_beta(press::AbstractArray, Bx::AbstractArray, By::AbstractArray, Bz::AbstractArray)
    P_mag = magnetic_pressure(Bx, By, Bz)
    
    return press ./ P_mag
end

# Reconstruct signed reversible pressure work W_comp = -P div(v).
# The periodic cell-centered stencil estimates work from saved primitives;
# it does not reproduce pressure work from unstored Riemann face states.
# Keep it separate from positive-definite dissipation and numerical heating.
# Its box integral need not vanish. Promote operands before differencing,
# and use linear statistics so negative work is retained.

"""
    _accumulate_ddx!(D, F, dim, h) → D

Accumulate the periodic second-order central difference of `F` along `dim` INTO
the preallocated `Float64` array `D`:

```math
D_{ijk} \\mathrel{+}= \\frac{F_{ijk}^{+\\hat{d}} - F_{ijk}^{-\\hat{d}}}{2h}
```

with the neighbour index wrapped at both ends (the simulation IS periodic, so a
one-sided edge difference would be the wrong operator, not merely a less accurate
one).

`F` may be `Float32` (the snapshot dtype); each operand is promoted to `Float64`
before the subtraction. `D` must already be sized like `F`. `coef` scales the
contribution before it is added (`coef = -1` subtracts the derivative, which is how
[`curl_mag_periodic`](@ref) forms `∂_a F_b − ∂_b F_a` without a second scratch array).

This is the in-place counterpart of `ddx_periodic` in `emission_physics.jl`, which
is `circshift`-based and materialises **two** shifted copies per call — 8.6 GB per
copy for a `Float64` 1024³ grid. Accumulating three directions into one
preallocated array instead keeps [`velocity_divergence`](@ref) at a single extra
grid-sized array. The loops are ordered so the fastest-varying index `i` (≡ x1) is
innermost, and the wrapped neighbour offsets for `dim = 2, 3` are hoisted out of
that inner loop.
"""
function _accumulate_ddx!(D::Array{Float64,3}, F::AbstractArray{<:Real,3},
                          dim::Integer, h::Real; coef::Real = 1.0)
    n1, n2, n3 = size(D)
    size(F) == (n1, n2, n3) ||
        error("_accumulate_ddx!: shape mismatch, D is $(size(D)) but F is $(size(F)).")
    h > 0 || error("_accumulate_ddx!: spacing h must be positive, got $h.")
    inv2h = Float64(coef) / (2 * h)

    if dim == 1
        @inbounds for k in 1:n3, j in 1:n2
            for i in 1:n1
                ip = ifelse(i == n1, 1,  i + 1)
                im = ifelse(i == 1,  n1, i - 1)
                D[i, j, k] += (Float64(F[ip, j, k]) - Float64(F[im, j, k])) * inv2h
            end
        end
    elseif dim == 2
        @inbounds for k in 1:n3, j in 1:n2
            jp = ifelse(j == n2, 1,  j + 1)
            jm = ifelse(j == 1,  n2, j - 1)
            @simd for i in 1:n1
                D[i, j, k] += (Float64(F[i, jp, k]) - Float64(F[i, jm, k])) * inv2h
            end
        end
    elseif dim == 3
        @inbounds for k in 1:n3
            kp = ifelse(k == n3, 1,  k + 1)
            km = ifelse(k == 1,  n3, k - 1)
            for j in 1:n2
                @simd for i in 1:n1
                    D[i, j, k] += (Float64(F[i, j, kp]) - Float64(F[i, j, km])) * inv2h
                end
            end
        end
    else
        error("_accumulate_ddx!: dim must be 1, 2 or 3, got $dim.")
    end
    return D
end

"""
velocity_divergence(v1, v2, v3, dx1, dx2, dx3) -> Array{Float64,3}
    velocity_divergence(params, athdf_data) -> Array{Float64,3}

Compute div(v) with periodic second-order central differences in code units.
Array dimension d pairs with veld and dxd. Inputs are promoted to Float64
before subtraction; one grid-sized result is allocated.
The result is positive for expansion and negative for compression.
This is a cell-centered diagnostic, not the solver's face-state energy update.
"""
function velocity_divergence(v1::AbstractArray{<:Real,3}, v2::AbstractArray{<:Real,3},
                             v3::AbstractArray{<:Real,3},
                             dx1::Real, dx2::Real, dx3::Real)
    size(v1) == size(v2) == size(v3) ||
        error("velocity_divergence: velocity components have different shapes " *
              "($(size(v1)), $(size(v2)), $(size(v3))).")
    D = zeros(Float64, size(v1))
    _accumulate_ddx!(D, v1, 1, dx1)
    _accumulate_ddx!(D, v2, 2, dx2)
    _accumulate_ddx!(D, v3, 3, dx3)
    return D
end

velocity_divergence(params, athdf_data::Dict) =
    velocity_divergence(athdf_data["vel1"], athdf_data["vel2"], athdf_data["vel3"],
                        params.dx1, params.dx2, params.dx3)

"""
compressive_work(params, athdf_data; cgs=false) -> Array{Float64,3}

Compute signed reversible work -P div(v) using velocity_divergence.
Positive values heat converging gas; negative values cool expanding gas.
The periodic box integral equals the integral of v dot grad(P) and need not
vanish. Never add this term to positive-definite dissipation or log it before
binning. It estimates work from saved cells, not unstored solver face states.

With cgs=true, multiply by units.pres_cgs / units.time_cgs to return
 erg cm^-3 s^-1. The divergence array is overwritten in place.
"""
function compressive_work(params, athdf_data::Dict; cgs::Bool = false)
    W = velocity_divergence(params, athdf_data)          # ∇·v  [code]  (1 array)
    press = athdf_data["press"]
    size(press) == size(W) ||
        error("compressive_work: press is $(size(press)) but the velocity grid is $(size(W)).")
    pref = cgs ? -(params.units.pres_cgs / params.units.time_cgs) : -1.0
    # In-place: W ← -P (∇·v). Broadcasting a Float32 `press` against the Float64
    # `W` promotes element-by-element, so no Float64 copy of `press` is created.
    @. W = pref * press * W
    return W
end

"""
    compressive_work_sbp(params, athdf_data) → NamedTuple

Discrete summation-by-parts closure of the compressive-work operator on the
periodic box (test T2). With the SAME central stencil used for
``\\nabla\\!\\cdot\\mathbf v`` applied to ``P``,

```math
S_1 = \\sum_c P_c (\\nabla\\!\\cdot\\mathbf v)_c V_c, \\qquad
S_2 = \\sum_c \\mathbf v_c\\!\\cdot\\!(\\nabla_c P)_c V_c, \\qquad
S_1 + S_2 \\overset{!}{=} 0 ,
```

which is EXACT for this operator on a periodic grid (shifting the summation index
turns one into minus the other). It therefore tests the periodic wrap, the
axis/component pairing and the sign all at once, and — because the `Float32`→
`Float64` promotion of the inputs is exact — it does not depend on the `Float32`
origin of the snapshot arrays.

Sums use Neumaier compensated summation ([`_neumaier_dot`](@ref)): at 256³ (1.7×10⁷ cells) naive
accumulation would leave a ~10⁻¹² relative residue purely from summation order,
which is the size of the tolerance being tested.

# Returns
`(; S1, S2, denom, rel)` where `denom = Σ|P (∇·v)| V` and
`rel = |S1 + S2| / denom` — the number rubric R2 requires to be ≤ 1e-12.
"""
function compressive_work_sbp(params, athdf_data::Dict)
    press = athdf_data["press"]
    dV    = params.dx1 * params.dx2 * params.dx3

    # `divv` is scoped to the `let` rather than assigned and later set to `nothing`:
    # a local that is captured by an inner scope AND reassigned is boxed by Julia
    # (`Core.Box`, inferred `Any`), which would turn every one of the 1.7e7 (256³) /
    # 1.1e9 (1024³) element accesses in the reduction into a dynamic dispatch. The
    # `let` both keeps it concretely typed and frees it at the same point.
    S1, denom = let divv = velocity_divergence(params, athdf_data)   # array 1
        _neumaier_dot_abs(press, divv)
    end

    S2 = 0.0
    gradP = zeros(Float64, size(press))                          # array 2 (reused)
    for (comp, dim, h) in (("vel1", 1, params.dx1),
                           ("vel2", 2, params.dx2),
                           ("vel3", 3, params.dx3))
        fill!(gradP, 0.0)
        _accumulate_ddx!(gradP, press, dim, h)
        S2 += _neumaier_dot(athdf_data[comp], gradP)
    end

    S1 *= dV; S2 *= dV; denom *= dV
    return (; S1, S2, denom, rel = denom > 0 ? abs(S1 + S2) / denom : NaN)
end

"""
    _neumaier_dot(A, B) → Float64

Neumaier (improved Kahan–Babuška) compensated sum of the elementwise product
`A .* B`, without materialising it. Used where a reduction over every cell must
close to `Float64` round-off: at 256³ (1.7×10⁷ cells) a naive accumulation leaves a
``\\sim\\sqrt{N}\\,\\epsilon \\approx 10^{-12}`` relative residue, which is exactly the
size of the tolerance [`compressive_work_sbp`](@ref) is testing.

Both arrays are indexed linearly and promoted elementwise, so `A` may be the
snapshot's `Float32` `press` while `B` is a `Float64` derivative.
"""
function _neumaier_dot(A::AbstractArray, B::AbstractArray)
    length(A) == length(B) || error("_neumaier_dot: length mismatch.")
    s = 0.0; c = 0.0
    @inbounds for i in eachindex(B)
        v = Float64(A[i]) * B[i]
        t = s + v
        c += abs(s) >= abs(v) ? (s - t) + v : (v - t) + s
        s = t
    end
    return s + c
end

"""
    _neumaier_dot_abs(A, B) → (Float64, Float64)

[`_neumaier_dot`](@ref) and the compensated sum of `|A .* B|` in ONE pass, forming
the product once — used for ``\\sum P(\\nabla\\!\\cdot\\mathbf v)`` together with the
``\\sum|P(\\nabla\\!\\cdot\\mathbf v)|`` normalisation that the R2 residual is measured
against.
"""
function _neumaier_dot_abs(A::AbstractArray, B::AbstractArray)
    length(A) == length(B) || error("_neumaier_dot_abs: length mismatch.")
    s1 = 0.0; c1 = 0.0; s2 = 0.0; c2 = 0.0
    @inbounds for i in eachindex(B)
        v = Float64(A[i]) * B[i]
        t1 = s1 + v
        c1 += abs(s1) >= abs(v) ? (s1 - t1) + v : (v - t1) + s1
        s1 = t1
        a  = abs(v)
        t2 = s2 + a
        c2 += abs(s2) >= a ? (s2 - t2) + a : (a - t2) + s2
        s2 = t2
    end
    return (s1 + c1, s2 + c2)
end

"""
    curl_mag_periodic(B1, B2, B3, dx1, dx2, dx3) → Array{Float64,3}

``|\\nabla\\times\\mathbf B|`` from the cell-centred field by the SAME periodic
central stencil as [`velocity_divergence`](@ref).

This exists for the orientation guard (test T3): correlating it against the pgen's
in-situ `current_density` proves the array-dimension ↔ velocity/field-component
pairing used throughout this section is the right one. It is NOT a replacement for
the in-situ ``|J|``, which is built from the staggered face fields and resolves
1–2 cell current sheets that this wider 2Δx stencil smooths — see the note above
`turb_spectrum`.

Allocates two grid-sized `Float64` arrays (an accumulator plus one component
scratch), never three.
"""
function curl_mag_periodic(B1::AbstractArray{<:Real,3}, B2::AbstractArray{<:Real,3},
                           B3::AbstractArray{<:Real,3},
                           dx1::Real, dx2::Real, dx3::Real)
    acc = zeros(Float64, size(B1))     # accumulates |J|²
    tmp = zeros(Float64, size(B1))     # one component at a time
    # J = (∂2 B3 − ∂3 B2,  ∂3 B1 − ∂1 B3,  ∂1 B2 − ∂2 B1)
    for (Fp, dp, hp, Fm, dm, hm) in ((B3, 2, dx2, B2, 3, dx3),
                                     (B1, 3, dx3, B3, 1, dx1),
                                     (B2, 1, dx1, B1, 2, dx2))
        fill!(tmp, 0.0)
        _accumulate_ddx!(tmp, Fp, dp, hp)
        _accumulate_ddx!(tmp, Fm, dm, hm; coef = -1.0)
        @. acc += tmp * tmp
    end
    return sqrt.(acc)
end

# Production dissipation uses saved in-situ ohmic_heating and viscous_heating.
# Cell-centered derivatives are diagnostic cross-checks, not replacements.

"""
    turb_spectrum(params, athdf_data::Dict, energy::Symbol)

Compute the isotropic (shell-summed) turbulent energy power spectrum from 3D Athena++ simulations.

# Arguments
- `params`: A `SimulationParameters` struct.
- `athdf_data::Dict`: Dictionary of 3-D arrays read from an `.athdf` snapshot.
- `energy::Symbol`: Which energy channel to analyse:
  - `:kinetic`  — ``E(k) = \\frac{1}{2}|\\hat{\\mathbf{v}}|^2``.
  - `:magnetic` — ``M(k) = \\frac{1}{2}|\\hat{\\mathbf{B}}|^2``.
  - `:internal` — ``U(k) = \\frac{1}{2}|\\hat{\\delta e}|^2`` where
    ``\\delta e = e - \\langle e \\rangle`` is the internal-energy density fluctuation.
  - `:temperature` — ``T(k) = \\frac{1}{2}|\\hat{\\delta T}|^2`` where
    ``\\delta T = T - \\langle T \\rangle`` is the temperature fluctuation.

# Returns
- `(wave_numbers, energy_spectrum)` — both `Vector{Float64}`.
  - `wave_numbers`: geometric-mean bin centres in logarithmic k-space.
  - `energy_spectrum`: total spectral energy in each shell (sum of all modes
    whose ``|\\mathbf{k}|`` falls in the bin).

# Algorithm outline
1. Build a 3-D wavenumber grid ``|\\mathbf{k}|`` from `fftfreq`.
2. FFT the selected field(s) and compute per-mode energy ``\\hat{E}(\\mathbf{k})``.
3. Create logarithmic ``k``-bins spanning ``[k_{\\min}, k_{\\max}]``.
4. Accumulate ``\\hat{E}`` into the appropriate bin (shell-summation).

# References
- Fielding, Ripperda & Philippov (2023).
"""
function turb_spectrum(params, athdf_data::Dict, energy::Symbol; return_edges::Bool = false)

    # Extract grid parameters
    # CELL COUNTS come from the DATA; the BOX comes from the athinput. Refining a restart
    # (<mesh>/refinement = adaptive, numlevel = 2) doubles the cells per axis but does NOT
    # change the box, and `params.nx*` keeps describing the ROOT mesh — so taking nx from
    # params would build a k-grid and an FFT plan of the wrong shape. For a single-level
    # run `size(...)` equals `params.nx*` exactly, so nothing changes.
    # Read it off the field this channel is actually going to transform, so a caller that
    # passes a partial dict (several unit tests do) keeps working, and an unknown `energy`
    # still falls through to the "Unknown energy type" error below rather than a KeyError.
    nx1, nx2, nx3 = let probe = energy === :kinetic     ? "vel1"  :
                                energy === :magnetic    ? "Bcc1"  :
                                energy === :internal    ? "press" :
                                energy === :temperature ? "rho"   : ""
        haskey(athdf_data, probe) ? size(athdf_data[probe]) :
                                    (params.nx1, params.nx2, params.nx3)
    end
    Lx1, Lx2, Lx3 = params.Lx1, params.Lx2, params.Lx3  # Physical domain length along each axis (code units)
    N = nx1 * nx2 * nx3                                 # Total number of grid cells (used for DFT normalization)
    N_squared = fourier_cell_count_squared(N)

    # Build the wavenumber magnitude grid K(i,j,k) = |k̂| (rfft half-grid)
    # We use a REAL FFT (rfft): for a real field the spectrum is Hermitian,
    # v̂(−k) = conj(v̂(k)), so FFTW returns only the kx ≥ 0 half (first-axis length
    # nx1÷2+1). That halves the transform's memory and compute. `rfftfreq` gives the
    # nonnegative first-axis frequencies; axes 2 and 3 keep the full signed
    # `fftfreq` range. 2π converts cycles/code-length → angular wavenumber.
    kx = 2π .* rfftfreq(nx1, nx1 / Lx1)   # length nx1÷2+1, all ≥ 0
    ky = 2π .* fftfreq(nx2, nx2 / Lx2)
    kz = 2π .* fftfreq(nx3, nx3 / Lx3)

    # Broadcast 1-D wavenumber vectors into the 3-D half-grid via reshaping.
    # After this, K[i,j,k] = sqrt(kx[i]² + ky[j]² + kz[k]²), size (nx1÷2+1, nx2, nx3).
    kx3d, ky3d, kz3d = reshape(kx, :, 1, 1), reshape(ky, 1, :, 1), reshape(kz, 1, 1, :)
    K = @. sqrt(kx3d^2 + ky3d^2 + kz3d^2)

    # Hermitian multiplicity weight. Dropping kx < 0 removes one member of every
    # (±kx) conjugate pair EXCEPT the self-conjugate kx = 0 plane and — for even
    # nx1 — the Nyquist plane (kx index `end`), which already hold both members.
    # So every interior kx plane must be counted TWICE to recover the full-grid
    # shell power; the two boundary planes count once. Applied to `energy_hat`
    # before shell-summing, this makes the result identical to the full complex FFT.
    nkx = length(kx)
    wx1d = fill(2.0, nkx)
    wx1d[1] = 1.0                        # kx = 0 plane (self-conjugate)
    iseven(nx1) && (wx1d[nkx] = 1.0)     # Nyquist plane (present only for even nx1)
    wx = reshape(wx1d, :, 1, 1)

    # rfft the selected fields and accumulate spectral energy density
    # Cached FFTW.MEASURE real plan keyed on grid shape (see get_rfft_plan). Vector
    # channels sum their components into `energy_hat` ONE transform at a time, so
    # only a single ComplexF64 half-spectrum (8.6 GB at 1024³) is live at once
    # rather than all three components (was the dominant 1024³ memory spike).
    # Inputs are promoted to Float64 to match the Float64 plan and preserve the
    # previous (full-complex, Float64) precision exactly.
    pfft = get_rfft_plan(nx1, nx2, nx3)

    # Kinetic energy: E(k) = (1/2)|v̂|² / N²
    if energy == :kinetic
        energy_hat = zeros(Float64, size(K))
        for comp in ("vel1", "vel2", "vel3")
            comp_hat = pfft * Float64.(athdf_data[comp])
            @. energy_hat += 0.5 * abs2(comp_hat) / N_squared
            comp_hat = nothing                    # free before the next transform
        end

    # Magnetic energy: M(k) = (1/2)|B̂|² / N²
    elseif energy == :magnetic
        energy_hat = zeros(Float64, size(K))
        for comp in ("Bcc1", "Bcc2", "Bcc3")
            comp_hat = pfft * Float64.(athdf_data[comp])
            @. energy_hat += 0.5 * abs2(comp_hat) / N_squared
            comp_hat = nothing
        end

    # Internal energy fluctuation: U(k) = (1/2)|δê|² / N²
    elseif energy == :internal
        # Convert pressure to internal energy density:  e = P / (γ - 1)
        e_int = athdf_data["press"] ./ (params.gamma - 1.0)
        # Subtract the volume-averaged mean so the spectrum captures only fluctuations.
        δe = e_int .- (sum(e_int) / N)
        δe_hat = pfft * δe
        energy_hat = @. 0.5 * abs2(δe_hat) / N_squared

    # Temperature fluctuation: T(k) = (1/2)|δT̂|² / N²
    elseif energy == :temperature
        # Temperature from ideal gas law: T = P / ρ (in code units)
        T = temperature(athdf_data["rho"], athdf_data["press"])
        # Subtract the volume-averaged mean so the spectrum captures only fluctuations.
        δT = T .- (sum(T) / N)
        δT_hat = pfft * δT
        energy_hat = @. 0.5 * abs2(δT_hat) / N_squared

    else
        error("Unknown energy type :$energy. Supported: :kinetic, :magnetic, :internal, :temperature.")
    end

    # Restore the −kx modes the real FFT dropped so the shell sums below equal the
    # full complex-FFT spectrum exactly (see `wx` construction above).
    energy_hat .*= wx

    # Determine the range of non-zero wavenumbers [k_min, k_max]
    # k_min is the fundamental mode (longest wavelength that fits in the box).
    # k_max is the corner mode (shortest wavelength, set by the grid Nyquist).
    # The k = 0 mode (mean field) is intentionally excluded.
    k_min = typemax(Float64)
    k_max = zero(Float64)
    @inbounds for kval in K
        if kval > 0
            kval < k_min && (k_min = kval)
            kval > k_max && (k_max = kval)
        end
    end

    # Create logarithmically-spaced wavenumber bins
    k_max_safe = k_max * 1.00001
    # The number of bins scales as 4 × decades of wavenumber range, giving roughly 4 bins per decade.
    num_bins = max(1, ceil(Int, 4 * log10(k_max_safe / k_min)))
    # Bin edges are uniformly spaced in log10(k).
    k_bins = 10 .^ range(log10(k_min), log10(k_max_safe); length=num_bins + 1)
    # Bin centres are the geometric mean of adjacent edges, which is the midpoint in logarithmic space.
    wave_numbers = @. sqrt(k_bins[1:end-1] * k_bins[2:end])

    # Shell-summation: accumulate spectral energy into bins
    # For each Fourier mode, find which bin its |k̂| belongs to using a
    # binary search on the log-spaced edges, then add its energy to that bin.
    log_k_edges = log10.(k_bins)
    energy_spectrum = zeros(Float64, num_bins)

    # Flatten the 3-D arrays to 1-D for a simple linear loop.
    K_flat = vec(K)
    E_flat = vec(energy_hat)

    @inbounds for j in eachindex(K_flat)
        kval = K_flat[j]

        # Skip the k = 0 mode.
        kval <= 0.0 && continue

        # Binary search: find the largest bin-edge index ≤ log10(kval).
        idx = searchsortedlast(log_k_edges, log10(kval))

        # Guard against edge cases that could index out of bounds.
        if 1 <= idx <= num_bins
            energy_spectrum[idx] += real(E_flat[j])
        end
    end

    return return_edges ? (wave_numbers, energy_spectrum, k_bins) : (wave_numbers, energy_spectrum)
end

"""
    _logbins(T_min, T_max, num_bins)

Create `num_bins` logarithmically uniform bins spanning [`T_min`, `T_max`], where T can be any positive quantity.

# Returns
- `bin_centres::Vector{Float64}`: geometric-mean centre of each bin.
- `log_T_min::Float64`: log₁₀(T_min).
- `dlogT::Float64`: uniform bin width in log₁₀ space.
"""
function _logbins(T_min::Real, T_max::Real, num_bins::Int)
    log_T_min = log10(T_min)
    log_T_max = log10(T_max)
    log_edges = range(log_T_min, log_T_max; length = num_bins + 1)
    dlogT     = Float64(log_edges[2] - log_edges[1])
    bin_centres = @. 10.0^(0.5 * (log_edges[1:end-1] + log_edges[2:end]))
    return bin_centres, log_T_min, dlogT
end

"""
    _bin_accumulate!(sum_Q, sum_W, T_field, Q_field, weights, T_min, T_max, log_T_min, dlogT, num_bins)

Single O(N) pass over flattened 3-D arrays. For every cell whose independent variable falls in [`T_min`, `T_max`], accumulate:

- `sum_Q[bin]  += w_i * Q_i`
- `sum_W[bin]  += w_i`

where `w_i` is the per-cell weight and `Q_i` is the quantity being binned.

When computing a plain PDF (no secondary quantity), pass `Q_field = nothing` and only `sum_W` is accumulated; `sum_Q` is left untouched.
It is because the PDF calculates the fractional contribution of the bin w_i to the total sum_W, so we don't need to accumulate the quantity Q_i into sum_Q.
"""
function _bin_accumulate!(sum_Q::Vector{Float64}, sum_W::Vector{Float64},
                          T_field::AbstractArray, Q_field::Union{AbstractArray, Nothing}, weights::AbstractArray,
                          T_min::Real, T_max::Real, log_T_min::Float64, dlogT::Float64, num_bins::Int)
    T_flat = vec(T_field)
    w_flat = vec(weights)
    has_Q  = !isnothing(Q_field)
    Q_flat = has_Q ? vec(Q_field) : T_flat   # placeholder; never read if has_Q == false

    @inbounds for i in eachindex(T_flat)
        Ti = T_flat[i]
        (Ti < T_min || Ti > T_max) && continue

        idx = clamp(floor(Int, (log10(Ti) - log_T_min) / dlogT) + 1, 1, num_bins)

        wi = w_flat[i]
        sum_W[idx] += wi
        if has_Q
            sum_Q[idx] += wi * Q_flat[i]
        end
    end
    return nothing
end

"""
    _collect_by_bin(T_field, Q_field, T_min, T_max, log_T_min, dlogT, num_bins)
        → Vector{Vector{Float64}}

Group cell values of `Q_field` by their corresponding `T_field` value into `num_bins` logarithmic
temperature bins. Returns a `Vector{Vector{Float64}}` of length `num_bins`; entry `k` holds every
`Q_i` whose `T_i` fell in bin `k`. Cells with `Ti ∉ [T_min, T_max]` are skipped.

This is the non-linear analogue of `_bin_accumulate!`: it is required for aggregators that cannot be
expressed as a streaming weighted sum (e.g. `median`, percentiles, robust statistics). Memory cost
is ``O(N_{\\mathrm{cells}})``; for very large grids consider whether a streaming algorithm suffices.
"""
function _collect_by_bin(T_field::AbstractArray, Q_field::AbstractArray,
                         T_min::Real, T_max::Real,
                         log_T_min::Float64, dlogT::Float64, num_bins::Int)
    T_flat = vec(T_field)
    Q_flat = vec(Q_field)
    bin_vals = [Float64[] for _ in 1:num_bins]
    @inbounds for i in eachindex(T_flat)
        Ti = T_flat[i]
        (Ti < T_min || Ti > T_max) && continue
        idx = clamp(floor(Int, (log10(Ti) - log_T_min) / dlogT) + 1, 1, num_bins)
        push!(bin_vals[idx], Float64(Q_flat[i]))
    end
    return bin_vals
end

"""
    _collect_by_bin_prealloc(T_field, Q_field, T_min, T_max, log_T_min, dlogT, num_bins)
        → Vector{Vector{Float64}}

Bit-for-bit the same result as [`_collect_by_bin`](@ref) — every in-range `Q_i`
grouped by its `T_i`'s logarithmic bin, in linear-index order — built in TWO passes
(count, then fill exact-size vectors) instead of one pass of `push!`.

The reason is memory, and it is measurable. `push!` grows a `Vector` geometrically,
so collecting N values churns through a doubling sequence of intermediate buffers
and leaves up to 2× capacity slack: measured on the fiducial 256³ snapshot,
`avg_comp_work` with the `_collect_by_bin` band ALLOCATED 8.46 grid-size `Float64`
arrays against `avg_visc_heat`'s 2.50 — ~6 extra, against a budget of 2. Counting
first allocates each bin exactly once at its final length, which brings that to one
grid-size array of collected values (plus the `Int` count/cursor vectors, which are
`num_bins` long, not `N`).

`_collect_by_bin` is left untouched: `avg_beta(method = :median)` depends on it and
its output must stay byte-identical.
"""
function _collect_by_bin_prealloc(T_field::AbstractArray, Q_field::AbstractArray,
                                  T_min::Real, T_max::Real,
                                  log_T_min::Float64, dlogT::Float64, num_bins::Int)
    T_flat = vec(T_field)
    Q_flat = vec(Q_field)

    counts = zeros(Int, num_bins)
    @inbounds for i in eachindex(T_flat)
        Ti = T_flat[i]
        (Ti < T_min || Ti > T_max) && continue
        idx = clamp(floor(Int, (log10(Ti) - log_T_min) / dlogT) + 1, 1, num_bins)
        counts[idx] += 1
    end

    bin_vals = [Vector{Float64}(undef, counts[b]) for b in 1:num_bins]
    cursor   = ones(Int, num_bins)
    @inbounds for i in eachindex(T_flat)
        Ti = T_flat[i]
        (Ti < T_min || Ti > T_max) && continue
        idx = clamp(floor(Int, (log10(Ti) - log_T_min) / dlogT) + 1, 1, num_bins)
        bin_vals[idx][cursor[idx]] = Float64(Q_flat[i])
        cursor[idx] += 1
    end
    return bin_vals
end

"""
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, Q_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

Extended O(N) pass that accumulates per-bin sums for BOTH the linear weighted mean
of `Q_field` AND a weighted log-space dispersion within each bin:

- `sum_W[bin]      += w_i`
- `sum_Q[bin]      += w_i * Q_i`
- `sum_logQ[bin]   += w_i * log_10(Q_i)`        (only for cells with `Q_i > 0`)
- `sum_logQ2[bin]  += w_i * (log_10(Q_i))^2`    (only for cells with `Q_i > 0`)

The log accumulators are paired with [`_scatter_bounds_log`](@ref) to build a
multiplicative 2σ scatter band around the linear mean — the natural representation
for positive, heavy-tailed turbulence quantities (`ρ`, `P`, `β`, `η J²`, …) on
log-log axes. Non-positive cell values are skipped from the log accumulators only;
they still contribute to `sum_W` and `sum_Q` so the central value is unaffected.
"""
function _bin_accumulate_with_scatter!(sum_Q::Vector{Float64},     sum_W::Vector{Float64},
                                       sum_logQ::Vector{Float64},  sum_logQ2::Vector{Float64},
                                       T_field::AbstractArray, Q_field::AbstractArray, weights::AbstractArray,
                                       T_min::Real, T_max::Real, log_T_min::Float64, dlogT::Float64, num_bins::Int)
    T_flat = vec(T_field)
    w_flat = vec(weights)
    Q_flat = vec(Q_field)

    @inbounds for i in eachindex(T_flat)
        Ti = T_flat[i]
        (Ti < T_min || Ti > T_max) && continue

        idx = clamp(floor(Int, (log10(Ti) - log_T_min) / dlogT) + 1, 1, num_bins)

        wi = w_flat[i]
        Qi = Float64(Q_flat[i])
        sum_W[idx] += wi
        sum_Q[idx] += wi * Qi
        if Qi > 0.0
            logQ = log10(Qi)
            sum_logQ[idx]  += wi * logQ
            sum_logQ2[idx] += wi * logQ^2
        end
    end
    return nothing
end

"""
    _scatter_bounds_log(centre, sum_W, sum_logQ, sum_logQ2; nsigma = 2)
        → (lo::Vector{Float64}, hi::Vector{Float64})

Convert the weighted log-space accumulators produced by
[`_bin_accumulate_with_scatter!`](@ref) into a *multiplicative* ±`nsigma`σ scatter
band that is symmetric in log space:

```math
\\sigma_{\\log_{10} Q}^2 \\;=\\; \\frac{\\sum_i w_i (\\log_{10} Q_i)^2}{\\sum_i w_i}
                              \\;-\\; \\left(\\frac{\\sum_i w_i \\log_{10} Q_i}{\\sum_i w_i}\\right)^2
```

```math
\\mathrm{lo}_b \\;=\\; \\mathrm{centre}_b \\times 10^{-n_\\sigma\\,\\sigma_{\\log_{10} Q}},
\\qquad
\\mathrm{hi}_b \\;=\\; \\mathrm{centre}_b \\times 10^{+n_\\sigma\\,\\sigma_{\\log_{10} Q}}.
```

Centring the band on `centre` (the value that is actually plotted) guarantees that
the shaded ribbon always brackets the line. The half-width is set by the bin's
weighted log-space standard deviation of `Q`, which is the standard measure of
dispersion for positive, broad-distribution quantities in plasma turbulence
simulations (Federrath; Schekochihin; Fielding et al. 2023). Empty bins
(`sum_W ≤ 0`) and bins where `centre ≤ 0` yield `NaN`.

`nsigma = 2` (default, ≈95% Gaussian coverage) is the field convention for
showing the bulk spread of cell values within a temperature bin; `nsigma = 3`
extends to ≈99.7% if rare-event tails are the focus.
"""
function _scatter_bounds_log(centre::AbstractVector{<:Real}, sum_W::Vector{Float64},
                             sum_logQ::Vector{Float64}, sum_logQ2::Vector{Float64};
                             nsigma::Real = 2)
    num_bins = length(centre)
    lo = Vector{Float64}(undef, num_bins)
    hi = Vector{Float64}(undef, num_bins)
    @inbounds for i in 1:num_bins
        c = centre[i]
        if sum_W[i] > 0.0 && isfinite(c) && c > 0.0
            log_mean = sum_logQ[i]  / sum_W[i]
            log_var  = sum_logQ2[i] / sum_W[i] - log_mean^2
            log_std  = sqrt(max(log_var, 0.0))
            factor   = 10.0^(nsigma * log_std)
            lo[i] = c / factor
            hi[i] = c * factor
        else
            lo[i] = NaN
            hi[i] = NaN
        end
    end
    return lo, hi
end

"""
    _percentile_bounds(bin_vals; nsigma = 2) → (lo, hi)

Per-bin Gaussian-equivalent percentile bounds for the `:median` aggregator —
the robust analogue of [`_scatter_bounds_log`](@ref) when no weighted log
accumulator is available. For a Gaussian distribution the ±`nsigma`σ band
corresponds to the two-tail percentiles:

- `nsigma = 1` → 15.866% / 84.134%   (≈68% coverage)
- `nsigma = 2` → 2.275%  / 97.725%   (≈95% coverage, default)
- `nsigma = 3` → 0.135%  / 99.865%   (≈99.7% coverage)

Bins with fewer than two collected cells return `NaN`.
"""
function _percentile_bounds(bin_vals::Vector{Vector{Float64}}; nsigma::Real = 2)
    p_lo, p_hi = if nsigma == 1
        0.15865525393145707, 0.8413447460685429
    elseif nsigma == 2
        0.022750131948179195, 0.9772498680518208
    elseif nsigma == 3
        0.0013498980316301035, 0.9986501019683699
    else
        error("nsigma = $nsigma not supported in _percentile_bounds; use 1, 2, or 3.")
    end

    num_bins = length(bin_vals)
    lo = Vector{Float64}(undef, num_bins)
    hi = Vector{Float64}(undef, num_bins)
    @inbounds for i in 1:num_bins
        v = bin_vals[i]
        if length(v) >= 2
            lo[i] = quantile(v, p_lo)
            hi[i] = quantile(v, p_hi)
        else
            lo[i] = NaN
            hi[i] = NaN
        end
    end
    return lo, hi
end

"""
    temp_pdf(params, athdf_data::Dict, T_min::Real, T_max::Real; method::Symbol = :volume, num_bins::Int = 128)

Compute the weighted probability density distribution of temperature in logarithmic bins.

The returned quantity is ``df/d\\log_{10} T``, normalised so that
```math
\\int_{\\log T_{\\min}}^{\\log T_{\\max}} \\frac{df}{d\\log_{10} T}\\, d\\log_{10} T = 1,
```
where f is the fractional contribution of the bin to the total.

# Arguments
- `params`:      A `SimulationParameters` struct.
- `athdf_data`:  Dictionary of 3-D arrays from an `.athdf` snapshot.
- `T_min`:       Lower bound of the temperature range [code units].
- `T_max`:       Upper bound of the temperature range [code units].

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.

# Returns
- `(bin_centres, df_dlogT)` — both `Vector{Float64}`.
"""
function temp_pdf(params, athdf_data::Dict, T_min::Real, T_max::Real; method::Symbol = :volume, num_bins::Int = 128)

    method in (:volume, :mass) || error( "Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])

    # Per-cell weights
    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    # Bin setup
    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    # Accumulate (PDF only → Q_field = nothing)
    sum_Q = zeros(Float64, num_bins)   # unused
    sum_W = zeros(Float64, num_bins)
    _bin_accumulate!(sum_Q, sum_W, T_field, nothing, weights, T_min, T_max, log_T_min, dlogT, num_bins)

    # Normalise to df/dlog₁₀T
    W_total = sum(sum_W)
    df_dlogT = W_total > 0.0 ? sum_W ./ (W_total * dlogT) : zeros(Float64, num_bins)

    return bin_centres, df_dlogT
end

"""
    avg_beta(params, athdf_data::Dict, T_min::Real, T_max::Real;
             method::Symbol = :volume, mode::Symbol = :mean_of_ratios,
             num_bins::Int  = 128, nsigma::Real = 2)

Compute a temperature-binned summary of the plasma beta ``\\beta = P_{\\mathrm{gas}} / P_{\\mathrm{mag}}``,
together with a per-bin ±`nsigma`σ scatter band on the cell-level β distribution.

The central value depends on two independent choices — the per-bin aggregator (`method`) and the
definition of "binned β" (`mode`) — giving 3 × 2 = 6 distinct summaries. The differences between
them are diagnostic of turbulent intermittency: they coincide only when ``P_{\\mathrm{gas}}`` and
``1/P_{\\mathrm{mag}}`` are uncorrelated within a bin.

# Aggregator (`method`, mutually exclusive)
- `:volume` (default) — volume-weighted within each bin (``w_i = dV``).
- `:mass`             — mass-weighted within each bin (``w_i = \\rho_i\\, dV``).
- `:median`           — bin-wise median; ignores any weight (each cell counts equally). Robust to
                        intermittent outliers. Note: this aggregator collects every in-range cell
                        value into memory, so it uses ``O(N_{\\mathrm{cells}})`` extra storage per
                        snapshot (≈ 128 MB at 256³, ≈ 1 GB at 512³).

# Mode (definition of "binned β")
- `:mean_of_ratios` (default) — aggregate the cell-level ratio first:
  ```math
  \\hat\\beta(T) = \\operatorname{agg}_{i \\in \\mathrm{bin}}\\!\\left(\\frac{P_{\\mathrm{gas},i}}{P_{\\mathrm{mag},i}}\\right).
  ```
- `:ratio_of_means` — aggregate ``P_{\\mathrm{gas}}`` and ``P_{\\mathrm{mag}}`` separately and divide
  the two profiles afterwards:
  ```math
  \\hat\\beta(T) = \\frac{\\operatorname{agg}_{i \\in \\mathrm{bin}}(P_{\\mathrm{gas},i})}
                          {\\operatorname{agg}_{i \\in \\mathrm{bin}}(P_{\\mathrm{mag},i})}.
  ```
where ``\\operatorname{agg}`` is the weighted mean for `:volume`/`:mass` and the median for
`:median`. Under `:median` + `:ratio_of_means` the result is the ratio of bin-medians, not a
median of ratios.

# Scatter band
In every mode the band describes the *cell-level β distribution within each bin* — i.e. the
typical spread of β values that contribute to the bin — not the statistical uncertainty of
the central estimator. For `:volume`/`:mass` it is the log-symmetric multiplicative band
``\\beta_{\\mathrm{centre}} \\times 10^{\\pm n_\\sigma \\sigma_{\\log_{10} \\beta}}``; for
`:median` it is the percentile band at the Gaussian-equivalent ±`nsigma`σ quantiles.

# Keyword Arguments
- `method::Symbol = :volume`
- `mode::Symbol   = :mean_of_ratios`
- `num_bins::Int  = 128`
- `nsigma::Real   = 2` — width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, beta, lo, hi)` — all `Vector{Float64}`. Empty bins (or bins with a non-positive
  denominator under `:ratio_of_means`) yield `NaN` in all three of `beta`, `lo`, `hi`.
"""
function avg_beta(params, athdf_data::Dict, T_min::Real, T_max::Real;
                  method::Symbol = :volume,
                  mode::Symbol   = :mean_of_ratios,
                  num_bins::Int  = 128,
                  nsigma::Real   = 2)

    method in (:volume, :mass, :median) ||
        error("Unknown method :$method. Supported: :volume (default), :mass, :median.")
    mode in (:mean_of_ratios, :ratio_of_means) ||
        error("Unknown mode :$mode. Supported: :mean_of_ratios (default), :ratio_of_means.")

    # Common fields
    T_field    = temperature(athdf_data["rho"], athdf_data["press"])
    P_field    = athdf_data["press"]
    Pmag_field = magnetic_pressure(athdf_data["Bcc1"], athdf_data["Bcc2"], athdf_data["Bcc3"])
    β_field    = P_field ./ Pmag_field   # cell-level β — used for scatter in every mode

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    if method == :median
        # Median aggregator: collect cell values per bin, then reduce
        # The cell-level β bin always serves the percentile-based scatter band.
        β_bin = _collect_by_bin(T_field, β_field, T_min, T_max, log_T_min, dlogT, num_bins)
        if mode == :mean_of_ratios
            beta = [isempty(v) ? NaN : median(v) for v in β_bin]
        else  # :ratio_of_means  →  median(P_gas) / median(P_mag)
            P_bin    = _collect_by_bin(T_field, P_field,    T_min, T_max, log_T_min, dlogT, num_bins)
            Pmag_bin = _collect_by_bin(T_field, Pmag_field, T_min, T_max, log_T_min, dlogT, num_bins)
            beta = Vector{Float64}(undef, num_bins)
            @inbounds for i in 1:num_bins
                if isempty(P_bin[i]) || isempty(Pmag_bin[i])
                    beta[i] = NaN
                else
                    mpm = median(Pmag_bin[i])
                    beta[i] = mpm > 0.0 ? median(P_bin[i]) / mpm : NaN
                end
            end
        end
        lo, hi = _percentile_bounds(β_bin; nsigma = nsigma)
    else
        # Weighted aggregator (volume or mass)
        dV = params.dx1 * params.dx2 * params.dx3
        weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

        # Cell-level β accumulators always feed the log-space scatter band.
        sum_Qβ     = zeros(Float64, num_bins);  sum_Wβ     = zeros(Float64, num_bins)
        sum_logQβ  = zeros(Float64, num_bins);  sum_logQ2β = zeros(Float64, num_bins)
        _bin_accumulate_with_scatter!(sum_Qβ, sum_Wβ, sum_logQβ, sum_logQ2β,
                                      T_field, β_field, weights,
                                      T_min, T_max, log_T_min, dlogT, num_bins)

        if mode == :mean_of_ratios
            beta = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Qβ, sum_Wβ)]
        else  # :ratio_of_means
            # The Σw factor in the numerator and denominator cancels because the
            # weights are identical for both pressure fields, so only the sum_Q
            # accumulators are needed.
            sum_Qp = zeros(Float64, num_bins); sum_Wp = zeros(Float64, num_bins)
            sum_Qm = zeros(Float64, num_bins); sum_Wm = zeros(Float64, num_bins)
            _bin_accumulate!(sum_Qp, sum_Wp, T_field, P_field,    weights,
                             T_min, T_max, log_T_min, dlogT, num_bins)
            _bin_accumulate!(sum_Qm, sum_Wm, T_field, Pmag_field, weights,
                             T_min, T_max, log_T_min, dlogT, num_bins)
            beta = [qm > 0.0 ? qp / qm : NaN for (qp, qm) in zip(sum_Qp, sum_Qm)]
        end
        lo, hi = _scatter_bounds_log(beta, sum_Wβ, sum_logQβ, sum_logQ2β; nsigma = nsigma)
    end

    return bin_centres, beta, lo, hi
end

"""
    avg_rho(params, athdf_data::Dict, T_min::Real, T_max::Real;
            method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the gas density as a function of temperature, together
with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level ρ distribution:
```math
\\langle \\rho \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, \\rho_i}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_rho, lo, hi)` — all `Vector{Float64}`.
"""
function avg_rho(params, athdf_data::Dict, T_min::Real, T_max::Real;
                 method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])
    ρ_field = athdf_data["rho"]

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, ρ_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_rho = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi   = _scatter_bounds_log(mean_rho, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_rho, lo, hi
end

"""
    avg_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                 method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the gas pressure as a function of temperature, together
with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level P distribution:
```math
\\langle P \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, P_i}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

Useful for assessing how well the isobaric approximation holds across the temperature
range during the collapse driven by thermal instability. A flat ``\\langle P \\rangle(T)``
indicates strict isobaric behaviour.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_press, lo, hi)` — all `Vector{Float64}`.
"""
function avg_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                      method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])
    P_field = athdf_data["press"]

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, P_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_press = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi     = _scatter_bounds_log(mean_press, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_press, lo, hi
end

"""
    avg_mag_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                     method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the magnetic pressure ``P_{\\mathrm{mag}} = B^2 / 2`` as a
function of temperature, together with a per-bin ±`nsigma`σ multiplicative scatter band on
the cell-level ``P_{\\mathrm{mag}}`` distribution:
```math
\\langle P_{\\mathrm{mag}} \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, P_{\\mathrm{mag},i}}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

Useful for diagnosing how turbulent field amplification redistributes magnetic energy across
temperature phases — in particular, the rise of ``P_{\\mathrm{mag}}`` in the cold/dense phase
that drives plasma β toward unity and enables reconnection-mediated heating.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_press_mag, lo, hi)` — all `Vector{Float64}`.
"""
function avg_mag_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                          method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field    = temperature(athdf_data["rho"], athdf_data["press"])
    Pmag_field = magnetic_pressure(athdf_data["Bcc1"], athdf_data["Bcc2"], athdf_data["Bcc3"])

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, Pmag_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_press_mag = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi         = _scatter_bounds_log(mean_press_mag, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_press_mag, lo, hi
end

"""
    avg_total_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                       method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the **total pressure**
``P_{\\mathrm{tot}} = P_{\\mathrm{th}} + P_{\\mathrm{mag}} = P_{\\mathrm{gas}} + B^2/2``
as a function of temperature, together with a per-bin ±`nsigma`σ multiplicative scatter
band on the *cell-level* total-pressure distribution:
```math
\\langle P_{\\mathrm{tot}} \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, (P_{\\mathrm{th},i} + P_{\\mathrm{mag},i})}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

The total pressure is formed **per cell** (``P_{\\mathrm{th},i} + P_{\\mathrm{mag},i}``) and
then binned, so the returned scatter band reflects the true dispersion of the cell-level total
pressure. This is the scientifically correct estimator and is *not* equivalent to summing the
separate ``\\langle P_{\\mathrm{th}} \\rangle`` and ``\\langle P_{\\mathrm{mag}} \\rangle``
scatter bands: the means add (the weighted mean is linear), but the dispersions do not, because
``P_{\\mathrm{th}}`` and ``P_{\\mathrm{mag}}`` are correlated within a bin (e.g. anti-correlated
where magnetic support compensates a thermal-pressure deficit).

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_press_tot, lo, hi)` — all `Vector{Float64}`.
"""
function avg_total_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                            method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field    = temperature(athdf_data["rho"], athdf_data["press"])
    Pmag_field = magnetic_pressure(athdf_data["Bcc1"], athdf_data["Bcc2"], athdf_data["Bcc3"])
    Ptot_field = athdf_data["press"] .+ Pmag_field    # cell-level P_th + P_mag

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, Ptot_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_press_tot = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi         = _scatter_bounds_log(mean_press_tot, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_press_tot, lo, hi
end

"""
    avg_turb_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                      method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the isotropic turbulent (ram) pressure
``P_{\\mathrm{turb}} = \\tfrac{1}{3}\\rho |\\mathbf{v}|^2`` as a function of temperature,
together with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level
``P_{\\mathrm{turb}}`` distribution:
```math
\\langle P_{\\mathrm{turb}} \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, P_{\\mathrm{turb},i}}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

``P_{\\mathrm{turb}} = \\tfrac{1}{3}\\rho|\\mathbf{v}|^2`` is the isotropic part of the Reynolds
stress — the kinetic analogue of the thermal pressure ``P = nkT`` and the natural quantity to
compare against it (in code units ``P_{\\mathrm{turb}}/P_{\\mathrm{th}} = \\gamma\\,\\mathcal{M}^2/3``).
It is a *pressure* only in this averaged sense; per cell ``\\tfrac13\\rho|\\mathbf{v}|^2`` is merely
⅔ of the kinetic energy density.  No mean-velocity subtraction is applied — the OU driver removes
the net momentum each step, so the bulk velocity is ≈ 0 and δv ≈ v (same convention as `avg_vrms`).

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_press_turb, lo, hi)` — all `Vector{Float64}`.
"""
function avg_turb_pressure(params, athdf_data::Dict, T_min::Real, T_max::Real;
                           method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field     = temperature(athdf_data["rho"], athdf_data["press"])
    Pturb_field = turbulent_pressure(athdf_data["rho"], athdf_data["vel1"],
                                     athdf_data["vel2"], athdf_data["vel3"])

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, Pturb_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_press_turb = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi          = _scatter_bounds_log(mean_press_turb, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_press_turb, lo, hi
end

"""
    avg_ohm(params, athdf_data::Dict, T_min::Real, T_max::Real;
            method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the Ohmic heating rate ``\\eta J^2`` as a function of
temperature, together with a per-bin ±`nsigma`σ multiplicative scatter band on the
cell-level ``\\eta J^2`` distribution:
```math
\\langle \\eta J^2 \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, \\eta J_i^2}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

The Ohmic heating rate ``\\eta J^2`` is read straight from the in-situ field
`athdf_data["ohmic_heating"]` (computed in the Athena++ pgen from the staggered face
fields, in code units) and converted to cgs by the single prefactor
`units.pres_cgs / units.time_cgs`. Post-processing no longer differentiates ``B``.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_ohm, lo, hi)` — all `Vector{Float64}`, in cgs (erg cm⁻³ s⁻¹).
"""
function avg_ohm(params, athdf_data::Dict, T_min::Real, T_max::Real;
                 method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])
    # In-situ Ohmic heating η J² (code units, from the pgen) → cgs (erg cm⁻³ s⁻¹)
    # by the single unit prefactor unit_pres/unit_time (matches `unit_gam`).
    ηJ2_field = athdf_data["ohmic_heating"] .* (params.units.pres_cgs / params.units.time_cgs)

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, ηJ2_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_ohm = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi   = _scatter_bounds_log(mean_ohm, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_ohm, lo, hi
end

"""
    avg_visc_heat(params, athdf_data::Dict, T_min::Real, T_max::Real;
                  method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the **viscous heating rate**
``\\Phi_{\\mathrm{visc}} = 2\\rho\\nu\\, S_{ij}S_{ij}`` as a function of temperature,
together with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level
``\\Phi_{\\mathrm{visc}}`` distribution:
```math
\\langle \\Phi_{\\mathrm{visc}} \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, \\Phi_{\\mathrm{visc},i}}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

The cell-level dissipation field is read straight from the in-situ field
`athdf_data["viscous_heating"]` (computed in the Athena++ pgen with the same compact
face stencils the viscous operator applies, in code units) and converted to cgs by the
single prefactor `units.pres_cgs / units.time_cgs` — the direct viscous-channel
analogue of [`avg_ohm`](@ref).

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_visc, lo, hi)` — all `Vector{Float64}`, in cgs (erg cm⁻³ s⁻¹).
"""
function avg_visc_heat(params, athdf_data::Dict, T_min::Real, T_max::Real;
                       method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field    = temperature(athdf_data["rho"], athdf_data["press"])
    # In-situ viscous heating 2 ρ ν S_ij S_ij (code units, from the pgen) → cgs
    # (erg cm⁻³ s⁻¹) by the same unit_pres/unit_time prefactor as η J².
    visc_field = athdf_data["viscous_heating"] .* (params.units.pres_cgs / params.units.time_cgs)

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, visc_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_visc = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi    = _scatter_bounds_log(mean_visc, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_visc, lo, hi
end

"""
avg_comp_work(params, athdf_data, T_min, T_max;
                  method=:volume, num_bins=128, nsigma=2, scatter=true)

Return temperature-bin centers, weighted mean -P div(v), and lower/upper
cell-distribution percentiles. Rates are in erg cm^-3 s^-1; temperature
bounds are in code units. method selects volume or mass weighting.

The signed work and its percentile band use linear statistics. They must not
enter the positive-definite dissipation sum. nsigma specifies the equivalent
Gaussian percentile coverage, not an error on the mean. Bounds may cross zero
and cannot then be shown directly on logarithmic axes.

One Float64 cube stores work; scatter=true needs another cell-sized buffer.
Use scatter=false to omit that buffer and return NaN bounds.
"""
function avg_comp_work(params, athdf_data::Dict, T_min::Real, T_max::Real;
                       method::Symbol = :volume, num_bins::Int = 128,
                       nsigma::Real = 2, scatter::Bool = true)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])
    # -P ∇·v in cgs (erg cm⁻³ s⁻¹) — SIGNED. Reconstructed from the snapshot's own
    # primitive state, not read from a user_out_var: it is the one internal-energy
    # source term the pgen does not write in situ.
    W_field = compressive_work(params, athdf_data; cgs = true)

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q = zeros(Float64, num_bins); sum_W = zeros(Float64, num_bins)
    _bin_accumulate!(sum_Q, sum_W, T_field, W_field, weights,
                     T_min, T_max, log_T_min, dlogT, num_bins)
    mean_Wcomp = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]

    if scatter
        bin_vals = _collect_by_bin_prealloc(T_field, W_field, T_min, T_max, log_T_min, dlogT, num_bins)
        lo, hi   = _percentile_bounds(bin_vals; nsigma = nsigma)
    else
        lo = fill(NaN, num_bins); hi = fill(NaN, num_bins)
    end

    return bin_centres, mean_Wcomp, lo, hi
end

# The volumetric cooling rate & cooling time helpers (cooling_rate_cgs / cooling_time_cgs)
# live in parameters.jl alongside the NE_NH_PER_NTOT2 constant — single source of truth.
# The Athena++ Townsend solver applies ε_cool = n_e n_H Λ (fixed fully-ionized n_e, n_H),
# so all cooling-rate diagnostics below go through those helpers, NOT raw n_tot² Λ.

"""
avg_heat_cool_frac(params, athdf_data, T_min, T_max, cool_table;
                       method=:volume, mode=nothing, channel=:ohmic,
                       num_bins=128, nsigma=2, scatter=true)

Return bin centers, a heating/cooling estimator, and cell-distribution bounds.
Both rates are evaluated in cgs. Cooling is n_e n_H Lambda(T), using the run's
table and fixed composition. Temperature bounds are in code units.

channel selects saved :ohmic, saved :viscous, their :total, or reconstructed
signed :compressive work. method selects volume or mass weights.
mode=:mean_of_ratios averages cell ratios; :ratio_of_means divides weighted
bin-total heating by cooling. mode=nothing selects mean_of_ratios for
positive dissipation and ratio_of_means for compressive work. The latter
rejects mean_of_ratios and remains separate from :total.

Dissipative bounds describe logarithmic cell scatter. Compressive bounds are
linear percentiles; scatter=false omits their additional cell-sized buffer.
nsigma controls cell scatter, not uncertainty on the central estimator.
The returned mean and bounds may be negative for compressive work.
"""
function avg_heat_cool_frac(params, athdf_data::Dict, T_min::Real, T_max::Real,
                            cool_table::Dict;
                            method::Symbol  = :volume,
                            mode::Union{Symbol,Nothing} = nothing,
                            channel::Symbol = :ohmic,
                            num_bins::Int   = 128,
                            nsigma::Real    = 2,
                            scatter::Bool   = true)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")
    channel in (:ohmic, :viscous, :total, :compressive) ||
        error("Unknown channel :$channel. Supported: :ohmic (default), :viscous, :total, :compressive.")

    # `mode` defaults PER CHANNEL. The positive-definite dissipation channels keep
    # the historical :mean_of_ratios default (so every existing call site is
    # numerically unchanged); the SIGNED :compressive channel has no valid
    # mean-of-ratios estimator and both defaults to and requires :ratio_of_means.
    if mode === nothing
        mode = channel === :compressive ? :ratio_of_means : :mean_of_ratios
    end
    mode in (:mean_of_ratios, :ratio_of_means) ||
        error("Unknown mode :$mode. Supported: :mean_of_ratios (Option A, default), :ratio_of_means (Option B).")
    (channel === :compressive && mode === :mean_of_ratios) &&
        error("channel = :compressive requires mode = :ratio_of_means. W_comp is SIGNED, so the mean " *
              "of cell-level ratios is ill-conditioned (cells with a vanishing n_e n_H Λ dominate the " *
              "bin average with either sign) and its log-space scatter band is undefined. Use the " *
              "bin-total form R_comp = Σ w W_comp / Σ w (n_e n_H Λ).")

    # Temperature in code units (binning variable)
    T_field = temperature(athdf_data["rho"], athdf_data["press"])

    # Heating rate in cgs, read from the in-situ field(s)
    # The pgen writes η J² → "ohmic_heating" and 2ρν S_ij S_ij → "viscous_heating"
    # (both code units); the cgs conversion is the single factor unit_pres/unit_time
    # (matches `unit_gam`). `channel` selects which heating powers the numerator:
    # :ohmic → η J²    :viscous → Φ_visc    :total → η J² + Φ_visc
    # :compressive → W_comp = -P ∇·v, reconstructed from the snapshot's primitive
    # state by `compressive_work` (which applies the SAME cgs
    # prefactor internally), so it bypasses the code-units branch.
    units    = params.units
    heat_cgs = if channel === :compressive
        compressive_work(params, athdf_data; cgs = true)
    else
        heat_code = channel === :ohmic   ? athdf_data["ohmic_heating"]   :
                    channel === :viscous ? athdf_data["viscous_heating"] :
                                           (athdf_data["ohmic_heating"] .+ athdf_data["viscous_heating"])
        heat_code .* (units.pres_cgs / units.time_cgs)
    end

    # Volumetric cooling rate n_e n_H Λ(T) in cgs (Townsend convention)
    # Number density: unit_rho = unit_n × amu × μ ⇒ n_cgs = ρ_code × unit_n
    n_cgs = athdf_data["rho"] .* units.n_cgs

    # Cell-by-cell Λ(T_cgs) via log-log linear interpolation (exact within each PPL segment)
    Lambda_field = Array{Float64}(undef, size(T_field))
    @inbounds for i in eachindex(T_field)
        T_cgs = Float64(T_field[i]) * units.temp_cgs
        Lambda_field[i] = interp_cool_table(cool_table, T_cgs; column = "Lambda")
    end

    cool_cgs = cooling_rate_cgs.(n_cgs, Lambda_field)   # n_e n_H Λ (matches the Townsend solver)

    # Standard temperature-binning
    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    # SIGNED channel: bin-total ratio + LINEAR-space percentile band
    # The accumulators below take log10 of the cell-level ratio and would silently
    # discard every cell where W_comp < 0 (half of them, by construction), so the
    # signed channel takes its own early-returning path:
    #
    # R_comp(bin) = Σ_c w_c W_comp,c / Σ_c w_c (n_e n_H Λ)_c
    #
    # — the bin-total form, which is the one in which "heating balances cooling in
    # this gas" is literally true, with a linear-space ±nsigma-equivalent
    # percentile band on the cell-level ratio.
    if channel === :compressive
        sum_Qh = zeros(Float64, num_bins); sum_Wh = zeros(Float64, num_bins)
        sum_Qc = zeros(Float64, num_bins); sum_Wc = zeros(Float64, num_bins)
        _bin_accumulate!(sum_Qh, sum_Wh, T_field, heat_cgs, weights,
                         T_min, T_max, log_T_min, dlogT, num_bins)
        _bin_accumulate!(sum_Qc, sum_Wc, T_field, cool_cgs, weights,
                         T_min, T_max, log_T_min, dlogT, num_bins)
        mean_ratio = [qc > 0.0 ? qh / qc : NaN for (qh, qc) in zip(sum_Qh, sum_Qc)]

        if scatter
            # The collected values are one Float64 per cell on top of the cell-level
            # ratio itself; both are built only here, and only when the band is wanted.
            # `_collect_by_bin_prealloc` (not `_collect_by_bin`) — same output, but
            # counted-then-filled, which avoids ~6 grid-arrays of `push!` growth churn.
            ratio_bin = _collect_by_bin_prealloc(T_field, heat_cgs ./ cool_cgs, T_min, T_max,
                                                 log_T_min, dlogT, num_bins)
            lo, hi = _percentile_bounds(ratio_bin; nsigma = nsigma)
        else
            lo = fill(NaN, num_bins); hi = fill(NaN, num_bins)
        end
        return bin_centres, mean_ratio, lo, hi
    end

    # Cell-level ratio — needed by the scatter band AND, in :mean_of_ratios, by the
    # central value itself, so on this path it is always built.
    ratio_field = heat_cgs ./ cool_cgs

    # Cell-level ratio accumulators — scatter band on the cell-level ratio in every mode.
    sum_Qr     = zeros(Float64, num_bins); sum_Wr     = zeros(Float64, num_bins)
    sum_logQr  = zeros(Float64, num_bins); sum_logQ2r = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Qr, sum_Wr, sum_logQr, sum_logQ2r,
                                  T_field, ratio_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    if mode == :mean_of_ratios
        # Mode A: bin-average the cell-by-cell ratio η J² / (n_e n_H Λ)
        mean_ratio = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Qr, sum_Wr)]
    else  # :ratio_of_means
        # Mode B: bin-average η J² and n_e n_H Λ separately, then divide
        # The Σ w_i in numerator and denominator cancels, so we only need
        # sum_Qh = Σ w·(η J²)  and  sum_Qc = Σ w·(n_e n_H Λ).
        sum_Qh = zeros(Float64, num_bins)
        sum_Qc = zeros(Float64, num_bins)
        sum_Wh = zeros(Float64, num_bins)
        sum_Wc = zeros(Float64, num_bins)
        _bin_accumulate!(sum_Qh, sum_Wh, T_field, heat_cgs, weights,
                         T_min, T_max, log_T_min, dlogT, num_bins)
        _bin_accumulate!(sum_Qc, sum_Wc, T_field, cool_cgs, weights,
                         T_min, T_max, log_T_min, dlogT, num_bins)

        mean_ratio = [qc > 0.0 ? qh / qc : NaN for (qh, qc) in zip(sum_Qh, sum_Qc)]
    end

    lo, hi = _scatter_bounds_log(mean_ratio, sum_Wr, sum_logQr, sum_logQ2r; nsigma = nsigma)

    return bin_centres, mean_ratio, lo, hi
end

"""
    avg_Edot_cool(params, athdf_data::Dict, T_min::Real, T_max::Real, cool_table::Dict;
                  method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the volumetric radiative cooling rate
``\\dot{E}_{\\mathrm{cool}} = n_e n_H\\,\\Lambda(T)`` (cgs, erg cm⁻³ s⁻¹; matches the
Townsend solver, see [`cooling_rate_cgs`](@ref)) as a function of temperature, together
with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level cooling rate:
```math
\\langle \\dot{E}_{\\mathrm{cool}} \\rangle(T) =
    \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, n_{e,i}\\, n_{H,i} \\, \\Lambda(T_i)}
         {\\sum_{i \\in \\mathrm{bin}} w_i}.
```

Inputs are taken cell-by-cell:
- number density ``n_{\\rm cgs} = \\rho_{\\rm code}\\,\\times\\,\\texttt{units.n\\_cgs}``,
- temperature   ``T_{\\rm cgs} = T_{\\rm code}\\,\\times\\,\\texttt{units.temp\\_cgs}``,
- cooling function ``\\Lambda(T_{\\rm cgs})`` from `cool_table` via `interp_cool_table`
  (log–log linear, exact within each PPL segment).

# Arguments
- `params`:      `SimulationParameters`.
- `athdf_data`:  Dictionary of 3-D arrays from an `.athdf` snapshot.
- `T_min`, `T_max`: code-units temperature window for the binning.
- `cool_table`:  Dict returned by `read_cool_table` (must contain `"T"` and `"Lambda"`).

# Keyword Arguments
- `method::Symbol = :volume`: `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: number of logarithmic temperature bins.
- `nsigma::Real = 2`: width of the scatter band (≈95% Gaussian coverage at 2σ).

# Returns
- `(bin_centres, mean_Edot_cool, lo, hi)` — all `Vector{Float64}` (cgs, erg cm⁻³ s⁻¹).
"""
function avg_Edot_cool(params, athdf_data::Dict, T_min::Real, T_max::Real,
                       cool_table::Dict;
                       method::Symbol = :volume,
                       num_bins::Int  = 128,
                       nsigma::Real   = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    units   = params.units
    T_field = temperature(athdf_data["rho"], athdf_data["press"])
    n_cgs   = athdf_data["rho"] .* units.n_cgs

    # Cell-by-cell Λ(T_cgs)
    Lambda_field = Array{Float64}(undef, size(T_field))
    @inbounds for i in eachindex(T_field)
        T_cgs = Float64(T_field[i]) * units.temp_cgs
        Lambda_field[i] = interp_cool_table(cool_table, T_cgs; column = "Lambda")
    end

    cool_cgs = cooling_rate_cgs.(n_cgs, Lambda_field)   # n_e n_H Λ [erg cm⁻³ s⁻¹]

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, cool_cgs, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_cool = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi    = _scatter_bounds_log(mean_cool, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_cool, lo, hi
end

"""
    avg_tcool(params, athdf_data::Dict, T_min::Real, T_max::Real, cool_table::Dict;
              method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the radiative cooling time
``t_{\\mathrm{cool}} = (3/2)\\,n_{\\rm tot} k_{\\rm B} T \\,/\\, (n_e n_H \\Lambda(T))`` (cgs, seconds)
as a function of temperature, together with a per-bin ±`nsigma`σ multiplicative scatter
band on the cell-level cooling time:
```math
t_{\\mathrm{cool},i} \\;=\\; \\frac{\\tfrac{3}{2}\\, n_{\\mathrm{tot},i}\\, k_{\\rm B}\\, T_i}
                                   {n_{e,i}\\, n_{H,i}\\,\\Lambda(T_i)}.
```

The numerator ``\\tfrac{3}{2} n_{\\rm tot} k_{\\rm B} T`` is the per-cell thermal-energy density of
an ideal monatomic gas; the denominator is the volumetric cooling rate
``\\dot{E}_{\\mathrm{cool}} = n_e n_H \\Lambda`` matching the Townsend solver (see
[`cooling_time_cgs`](@ref) / [`avg_Edot_cool`](@ref)). Inputs are taken cell-by-cell
(number density, temperature, cooling function — same conversions as in `avg_Edot_cool`).

The cooling time spans many decades across the cold (Λ peak, dense, short ``t_{\\rm cool}``)
and hot (Λ falling, dilute, long ``t_{\\rm cool}``) phases — log-axis display is essential.

# Arguments — identical to [`avg_Edot_cool`](@ref).

# Returns
- `(bin_centres, mean_tcool, lo, hi)` — all `Vector{Float64}` (cgs, seconds).
"""
function avg_tcool(params, athdf_data::Dict, T_min::Real, T_max::Real,
                   cool_table::Dict;
                   method::Symbol = :volume,
                   num_bins::Int  = 128,
                   nsigma::Real   = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    units       = params.units
    T_field     = temperature(athdf_data["rho"], athdf_data["press"])
    n_cgs       = athdf_data["rho"] .* units.n_cgs
    T_cgs_field = T_field .* units.temp_cgs

    # Cell-by-cell Λ(T_cgs)
    Lambda_field = Array{Float64}(undef, size(T_field))
    @inbounds for i in eachindex(T_field)
        T_cgs = Float64(T_field[i]) * units.temp_cgs
        Lambda_field[i] = interp_cool_table(cool_table, T_cgs; column = "Lambda")
    end

    # t_cool = (3/2 · n_tot · k_B · T) / (n_e n_H · Λ)  [s]  (cooling rate matches the solver)
    tcool_field = cooling_time_cgs.(n_cgs, T_cgs_field, Lambda_field; gamma = params.gamma)

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, tcool_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_tcool = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi     = _scatter_bounds_log(mean_tcool, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_tcool, lo, hi
end

"""
    avg_vrms(params, athdf_data::Dict, T_min::Real, T_max::Real;
             method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional RMS gas speed as a function of temperature, together with a
per-bin ±`nsigma`σ multiplicative scatter band on the cell-level speed ``|\\mathbf{v}|``:
```math
v_{\\mathrm{rms}}(T) = \\sqrt{\\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, |\\mathbf{v}_i|^2}
                                    {\\sum_{i \\in \\mathrm{bin}} w_i}},
\\qquad |\\mathbf{v}_i|^2 = v_{x,i}^2 + v_{y,i}^2 + v_{z,i}^2.
```

This is the natural per-phase measure of turbulent kinetic energy: the bulk kinetic energy per
unit mass in a bin is ``\\tfrac{1}{2} v_{\\mathrm{rms}}^2(T)``. It is *not* equivalent to
[`avg_Ms`](@ref) — that function bin-averages the local sonic Mach number
``|\\mathbf{v}_i|/c_{s,i}``, which is sensitive to the local sound speed (and therefore to the
phase). Reporting ``v_{\\mathrm{rms}}`` alongside ``\\langle\\mathcal{M}_s\\rangle`` separates the
"how fast does the gas move?" question from the "how supersonic is the local flow?" question.

The scatter band measures the dispersion of cell-level speeds ``|\\mathbf{v}_i|`` within
each bin. Because ``\\log_{10}|\\mathbf{v}| = \\tfrac{1}{2}\\log_{10}|\\mathbf{v}|^2``, the
weighted log-σ on ``|\\mathbf{v}|`` is just half the weighted log-σ on ``|\\mathbf{v}|^2``,
which we accumulate directly — no separate sqrt of the field is needed.

Returned in **code units**. Divide by an external reference (e.g. the initial sound speed
``c_{s,0} = \\sqrt{\\gamma\\, p_0/\\rho_0}``) at the call site if you want a dimensionless plot.

# Keyword Arguments
- `method::Symbol = :volume`: `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, v_rms, lo, hi)` — all `Vector{Float64}`.
"""
function avg_vrms(params, athdf_data::Dict, T_min::Real, T_max::Real;
                  method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field  = temperature(athdf_data["rho"], athdf_data["press"])
    v2_field = athdf_data["vel1"].^2 .+ athdf_data["vel2"].^2 .+ athdf_data["vel3"].^2

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    # Accumulate the weighted sum of v² (NOT |v|): the per-cell weighted mean of v²
    # is the right quantity to take a square root of for the RMS.
    # The log accumulators on v² will be converted to log-σ on |v| via
    # σ_log|v| = ½ σ_log(v²)  in the scatter-bound assembly below.
    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, v2_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    v_rms = [w > 0.0 ? sqrt(q / w) : NaN for (q, w) in zip(sum_Q, sum_W)]

    # Convert log-space σ on v² to a multiplicative band on v: factor_v = factor_v² ^ (1/2).
    lo = Vector{Float64}(undef, num_bins)
    hi = Vector{Float64}(undef, num_bins)
    @inbounds for i in 1:num_bins
        c = v_rms[i]
        if sum_W[i] > 0.0 && isfinite(c) && c > 0.0
            log_mean_v2 = sum_logQ[i]  / sum_W[i]
            log_var_v2  = sum_logQ2[i] / sum_W[i] - log_mean_v2^2
            log_std_v   = 0.5 * sqrt(max(log_var_v2, 0.0))     # σ_log|v| = ½ σ_log(v²)
            factor      = 10.0^(nsigma * log_std_v)
            lo[i] = c / factor
            hi[i] = c * factor
        else
            lo[i] = NaN
            hi[i] = NaN
        end
    end

    return bin_centres, v_rms, lo, hi
end

"""
    avg_valfven(params, athdf_data::Dict, T_min::Real, T_max::Real;
                method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional RMS Alfvén speed ``v_A = |\\mathbf{B}|/\\sqrt{\\rho}`` (code units,
μ₀ = 1) as a function of temperature, with a per-bin ±`nsigma`σ multiplicative scatter band —
the magnetic analogue of [`avg_vrms`](@ref).  Unlike the rms gas speed, ``v_A`` varies
strongly across the cold/hot phases (it does *not* flatten with T), so a single phase-average
is not representative; read off point values at the cold/hot equilibria instead.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, v_alfven, lo, hi)` — all `Vector{Float64}` (code units).
"""
function avg_valfven(params, athdf_data::Dict, T_min::Real, T_max::Real;
                     method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field   = temperature(athdf_data["rho"], athdf_data["press"])
    # Alfvén speed squared: v_A² = B²/ρ  (code units, μ₀ = 1)
    vA2_field = (athdf_data["Bcc1"].^2 .+ athdf_data["Bcc2"].^2 .+ athdf_data["Bcc3"].^2) ./ athdf_data["rho"]

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    # Bin v_A² (the additive quantity), then take √ for the RMS Alfvén speed; the
    # log accumulators on v_A² convert to a log-σ band on v_A via σ_log v_A = ½ σ_log v_A².
    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, vA2_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    v_alf = [w > 0.0 ? sqrt(q / w) : NaN for (q, w) in zip(sum_Q, sum_W)]

    lo = Vector{Float64}(undef, num_bins)
    hi = Vector{Float64}(undef, num_bins)
    @inbounds for i in 1:num_bins
        c = v_alf[i]
        if sum_W[i] > 0.0 && isfinite(c) && c > 0.0
            log_mean = sum_logQ[i]  / sum_W[i]
            log_var  = sum_logQ2[i] / sum_W[i] - log_mean^2
            log_std  = 0.5 * sqrt(max(log_var, 0.0))      # σ_log v_A = ½ σ_log v_A²
            factor   = 10.0^(nsigma * log_std)
            lo[i] = c / factor
            hi[i] = c * factor
        else
            lo[i] = NaN
            hi[i] = NaN
        end
    end

    return bin_centres, v_alf, lo, hi
end

"""
    avg_cs(params, athdf_data::Dict, T_min::Real, T_max::Real;
           method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional RMS adiabatic sound speed ``c_s = \\sqrt{\\gamma P/\\rho}`` (code units)
as a function of temperature, with a per-bin ±`nsigma`σ multiplicative scatter band — the same
recipe as [`avg_vrms`](@ref)/[`avg_valfven`](@ref).  Because ``c_s^2 = \\gamma P/\\rho = \\gamma T``
and the binning variable is ``T = P/\\rho`` itself, ``c_s`` is an essentially deterministic,
monotonic function of temperature (``c_s/c_{s,0} \\approx \\sqrt{T/T_0}``); point values at the
cold/hot equilibria are the natural summary.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, c_sound, lo, hi)` — all `Vector{Float64}` (code units).
"""
function avg_cs(params, athdf_data::Dict, T_min::Real, T_max::Real;
                method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field   = temperature(athdf_data["rho"], athdf_data["press"])
    # Sound speed squared: c_s² = γ P/ρ  (code units)
    cs2_field = params.gamma .* athdf_data["press"] ./ athdf_data["rho"]

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    # Bin c_s² (additive), then √ for the RMS sound speed; log accumulators on c_s²
    # convert to a log-σ band on c_s via σ_log c_s = ½ σ_log c_s².
    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, cs2_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    c_sound = [w > 0.0 ? sqrt(q / w) : NaN for (q, w) in zip(sum_Q, sum_W)]

    lo = Vector{Float64}(undef, num_bins)
    hi = Vector{Float64}(undef, num_bins)
    @inbounds for i in 1:num_bins
        c = c_sound[i]
        if sum_W[i] > 0.0 && isfinite(c) && c > 0.0
            log_mean = sum_logQ[i]  / sum_W[i]
            log_var  = sum_logQ2[i] / sum_W[i] - log_mean^2
            log_std  = 0.5 * sqrt(max(log_var, 0.0))      # σ_log c_s = ½ σ_log c_s²
            factor   = 10.0^(nsigma * log_std)
            lo[i] = c / factor
            hi[i] = c * factor
        else
            lo[i] = NaN
            hi[i] = NaN
        end
    end

    return bin_centres, c_sound, lo, hi
end

"""
    avg_Ms(params, athdf_data::Dict, T_min::Real, T_max::Real;
           method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

Compute the conditional mean of the sonic Mach number as a function of temperature, together
with a per-bin ±`nsigma`σ multiplicative scatter band on the cell-level ``\\mathcal{M}_s``
distribution:
```math
\\langle M_s \\rangle(T) = \\frac{\\sum_{i \\in \\mathrm{bin}} w_i \\, M_{s,i}}{\\sum_{i \\in \\mathrm{bin}} w_i}
```

The gas speed magnitude ``|\\mathbf{v}| = \\sqrt{v_x^2 + v_y^2 + v_z^2}`` is computed from the
three velocity components before being passed to `sonic_mach`.

# Keyword Arguments
- `method::Symbol = :volume`:  `:volume` or `:mass` weighting.
- `num_bins::Int = 128`: Number of logarithmic temperature bins.
- `nsigma::Real = 2`: Width of the scatter band; ≈95% Gaussian coverage at 2σ.

# Returns
- `(bin_centres, mean_Ms, lo, hi)` — all `Vector{Float64}`.
"""
function avg_Ms(params, athdf_data::Dict, T_min::Real, T_max::Real;
                method::Symbol = :volume, num_bins::Int = 128, nsigma::Real = 2)

    method in (:volume, :mass) || error("Unknown method :$method. Supported: :volume (default), :mass.")

    T_field = temperature(athdf_data["rho"], athdf_data["press"])

    vel_mag = sqrt.(athdf_data["vel1"].^2 .+ athdf_data["vel2"].^2 .+ athdf_data["vel3"].^2)
    Ms_field = sonic_mach(params.gamma, vel_mag, athdf_data["rho"], athdf_data["press"])

    dV = params.dx1 * params.dx2 * params.dx3
    weights = method == :volume ? fill(dV, size(T_field)) : athdf_data["rho"] .* dV

    bin_centres, log_T_min, dlogT = _logbins(T_min, T_max, num_bins)

    sum_Q     = zeros(Float64, num_bins); sum_W     = zeros(Float64, num_bins)
    sum_logQ  = zeros(Float64, num_bins); sum_logQ2 = zeros(Float64, num_bins)
    _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_logQ, sum_logQ2,
                                  T_field, Ms_field, weights,
                                  T_min, T_max, log_T_min, dlogT, num_bins)

    mean_Ms = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
    lo, hi  = _scatter_bounds_log(mean_Ms, sum_W, sum_logQ, sum_logQ2; nsigma = nsigma)

    return bin_centres, mean_Ms, lo, hi
end

# Filament-boundary masks use periodic temperature morphology.
# These geometric masks do not establish a physically resolved conductive layer.

"""
    _dilate_periodic(mask; niter = 1) → BitArray{3}

Morphological dilation of a 3-D Boolean mask with PERIODIC boundary conditions.

One iteration sets every cell that is `true` in `mask` *or* in any of its six
face neighbours (±x, ±y, ±z — the 3-D cross/von-Neumann structuring element).
`niter` iterations grow the mask by `niter` cells in each axial direction.
Periodicity is implemented via `circshift`.

# Arguments
- `mask`: 3-D Boolean array (`BitArray` or `Array{Bool,3}`).

# Keyword Arguments
- `niter::Int = 1`: number of dilation iterations (≥ 0; `0` returns a copy).

# Returns
- `BitArray{3}`: the dilated mask.
"""
function _dilate_periodic(mask::AbstractArray{Bool,3}; niter::Int = 1)
    niter >= 0 || error("niter must be ≥ 0, got $niter")
    out = BitArray(mask)
    for _ in 1:niter
        grown = copy(out)
        for d in 1:3, s in (-1, 1)
            shift = ntuple(i -> i == d ? s : 0, 3)
            grown .|= circshift(out, shift)
        end
        out = grown
    end
    return out
end

"""
    _erode_periodic(mask; niter = 1) → BitArray{3}

Morphological erosion of a 3-D Boolean mask with PERIODIC boundary conditions —
the dual of [`_dilate_periodic`](@ref): a cell survives one iteration only if it
*and all six* of its face neighbours are `true`. Implemented via the exact
duality `erode(M) = ¬ dilate(¬M)`, which holds for the symmetric 6-connectivity
structuring element. `niter` iterations peel `niter` cell layers off every
`true` region (regions thinner than `2 niter + 1` cells vanish entirely).

# Arguments / Keyword Arguments / Returns — as in [`_dilate_periodic`](@ref).
"""
function _erode_periodic(mask::AbstractArray{Bool,3}; niter::Int = 1)
    return .!_dilate_periodic(.!BitArray(mask); niter = niter)
end

"""
    _pdf_peaks(bin_centres, pdf; min_sep_dex = 0.7, peak_frac = 0.01)
        → (peaks::Vector{Int}, pdf_smoothed::Vector{Float64})

Find ALL significant peaks of a (temperature) PDF, returned as bin indices sorted
ascending in the binning variable. This is the trimodal-aware primitive behind
[`phase_threshold`](@ref) and [`mixing_layer_temperature`](@ref): a thermally
bistable, turbulent box has TWO stable phases (cold, hot) plus, in mass
weighting, a third turbulent-mixing-layer peak near
``T_{\\mathrm{mix}} = \\sqrt{T_{\\mathrm{cold}} T_{\\mathrm{hot}}}``, so a
"two-tallest-peaks" reduction can silently grab the wrong pair.

# Algorithm
1. 3-bin moving-average smoothing (edges keep their raw value).
2. Collect local maxima (strict rise on the left, non-rise on the right so
   flat-topped peaks register once).
3. Keep only peaks ≥ `peak_frac` of the tallest peak (rejects tail noise).
4. Merge peaks closer than `min_sep_dex` in log₁₀, keeping the taller — so each
   returned peak is a distinct mode.

# Returns
- `peaks`: bin indices of the significant peaks, ASCENDING in `bin_centres`
  (so `peaks[1]` is the coldest mode, `peaks[end]` the hottest). Length 0 or 1
  if the PDF is effectively single-phase.
- `pdf_smoothed`: the smoothed PDF, so callers can find valleys without
  re-smoothing.
"""
function _pdf_peaks(bin_centres::AbstractVector, pdf::AbstractVector;
                    min_sep_dex::Real = 0.7, peak_frac::Real = 0.01)
    num_bins = length(pdf)
    pdf_s = collect(float.(pdf))
    num_bins >= 3 || return (Int[], pdf_s)

    @inbounds for i in 2:(num_bins - 1)
        pdf_s[i] = (pdf[i-1] + pdf[i] + pdf[i+1]) / 3.0
    end

    cand = Int[]
    @inbounds for i in 2:(num_bins - 1)
        if pdf_s[i] > 0.0 && pdf_s[i] > pdf_s[i-1] && pdf_s[i] >= pdf_s[i+1]
            push!(cand, i)
        end
    end
    isempty(cand) && return (Int[], pdf_s)

    gmax = maximum(pdf_s[cand])
    sig  = [i for i in cand if pdf_s[i] >= peak_frac * gmax]   # already ascending in T

    # Merge modes closer than min_sep_dex in log₁₀ (keep the taller of the pair).
    log_centres = log10.(bin_centres)
    merged = Int[]
    @inbounds for i in sig
        if isempty(merged) || (log_centres[i] - log_centres[merged[end]]) >= min_sep_dex
            push!(merged, i)
        elseif pdf_s[i] > pdf_s[merged[end]]
            merged[end] = i
        end
    end
    return (merged, pdf_s)
end

"""
    _pdf_two_peaks(bin_centres, pdf; min_sep_dex = 1.0, peak_frac = 0.01)
        → (cold, hot, pdf_smoothed) | nothing

The two TALLEST significant peaks of a PDF (via [`_pdf_peaks`](@ref)), as
`(cold, hot, pdf_smoothed)` with `cold ≤ hot` the bin indices ascending in the
binning variable. Appropriate when the distribution is genuinely BIMODAL — e.g.
the gradient histogram in [`_gradient_threshold`](@ref) (a low-gradient "smooth"
mode and a high-gradient "interface" mode). For the possibly-trimodal
temperature PDF use [`_pdf_peaks`](@ref) and take the OUTER peaks instead.
Returns `nothing` if fewer than two significant peaks exist.
"""
function _pdf_two_peaks(bin_centres::AbstractVector, pdf::AbstractVector;
                        min_sep_dex::Real = 1.0, peak_frac::Real = 0.01)
    peaks, pdf_s = _pdf_peaks(bin_centres, pdf; min_sep_dex = min_sep_dex, peak_frac = peak_frac)
    length(peaks) < 2 && return nothing
    order = sortperm(pdf_s[peaks]; rev = true)        # tallest first
    lo, hi = minmax(peaks[order[1]], peaks[order[2]])
    return (cold = lo, hot = hi, pdf_smoothed = pdf_s)
end

"""
    phase_threshold(params, athdf_data; num_bins = 128, min_sep_dex = 1.0,
                    peak_frac = 0.01, fallback_frac = 0.1) → Float64

Automatic cold/hot phase temperature threshold [code units] from the valley of
the bimodal temperature PDF.

In the thermally bistable steady state the volume-weighted ``df/d\\log_{10}T``
has two peaks — the cold filament phase (near the cooling-floor temperature)
and the volume-filling hot phase (near ``T_0``) — separated by a deep valley
at the thermally unstable temperatures. The valley minimum is the natural,
parameter-free boundary for phase masks: it is insensitive to the exact bin
count and tracks the run's own equilibria instead of a hard-coded cut.

# Algorithm
1. Volume-weighted log-T PDF over ``T/T_0 \\in [10^{-3}, 10^{2}]`` via
   [`temp_pdf`](@ref) (same window as the diagnosis report pages).
2. Light 3-bin moving-average smoothing to suppress single-bin noise.
3. Locate local maxima; the primary peak is the global maximum, the secondary
   peak is the highest local maximum at least `min_sep_dex` away in
   ``\\log_{10}T``.
4. The threshold is the bin centre of the PDF minimum between the two peaks
   (middle bin if the valley is a flat/zero plateau).

If no acceptable secondary peak exists (single-phase box — e.g. before the
thermal instability has formed a cold phase, or after a full collapse), the
function warns and returns the fallback `fallback_frac * params.T0`.

# Keyword Arguments
- `num_bins::Int = 128`: log-T bins for the PDF.
- `min_sep_dex::Real = 1.0`: minimum peak separation in dex (cold/hot phases
  sit ≳ 2 dex apart, so 1 dex rejects same-phase substructure).
- `peak_frac::Real = 0.01`: secondary peak must reach this fraction of the
  primary peak height — rejects noise bumps in the PDF tails.
- `fallback_frac::Real = 0.05`: fallback threshold as a fraction of `params.T0`
  when the PDF is not bimodal. The default sits inside the thermally unstable
  gap between the cold peak (≈ 10⁻² T₀, near the cooling floor) and the hot
  peak (≈ T₀) but on the cold side of it, so a fallback never classifies warm
  transitional gas as filament. (For reference, the measured valley in the
  256³ fiducial run is ≈ 0.09 T₀.)

# Returns
- `Float64`: phase threshold temperature [code units].
"""
function phase_threshold(params, athdf_data::Dict;
                         num_bins::Int      = 128,
                         min_sep_dex::Real  = 1.0,
                         peak_frac::Real    = 0.01,
                         fallback_frac::Real = 0.05)

    T0    = params.T0
    T_min = 1e-3 * T0
    T_max = 1e2  * T0

    bin_centres, pdf = temp_pdf(params, athdf_data, T_min, T_max;
                                method = :volume, num_bins = num_bins)

    fallback = fallback_frac * T0
    peaks, pdf_s = _pdf_peaks(bin_centres, pdf; min_sep_dex = min_sep_dex, peak_frac = peak_frac)
    if length(peaks) < 2
        @warn "phase_threshold: temperature PDF has < 2 phase peaks ≥ $(min_sep_dex) dex " *
              "apart (single-phase box?); falling back to T_cut = $(fallback_frac) T₀."
        return Float64(fallback)
    end

    # Cold/warm boundary = valley between the two LOWEST-temperature peaks.
    # Using the FIRST valley (not the valley between the two TALLEST peaks)
    # keeps T_cut at the cold-phase edge even when the PDF is trimodal — a
    # turbulent-mixing-layer peak sits between the cold and hot phases. If
    # the valley is a flat (often zero-occupancy) plateau, take its middle.
    lo, hi = peaks[1], peaks[2]
    hi - lo >= 2 || return Float64(bin_centres[(lo + hi) ÷ 2])   # adjacent peaks (degenerate)
    valley = @view pdf_s[(lo + 1):(hi - 1)]
    vmin   = minimum(valley)
    flat   = findall(v -> v <= vmin * (1.0 + 1e-12) + 1e-300, valley)
    imid   = flat[(length(flat) + 1) ÷ 2] + lo   # back to absolute bin index
    return Float64(bin_centres[imid])
end

"""
    mixing_layer_temperature(params, athdf_data; method = :volume, num_bins = 96)
        → (T_mix, T_cold, T_hot, T_mid)

Turbulent-mixing-layer temperature from the phase structure of the temperature
PDF. In a two-phase thermally bistable medium the mixing layer — the gas being
turbulently stirred between the cold and hot stable phases — sits at the
GEOMETRIC-MEAN temperature
```math
T_{\\mathrm{mix}} = \\sqrt{T_{\\mathrm{cold}}\\,T_{\\mathrm{hot}}}
```
(Begelman & Fabian 1990), where ``T_{\\mathrm{cold}}`` and ``T_{\\mathrm{hot}}``
are the two STABLE-phase temperatures — the OUTER (coldest and hottest) peaks of
the PDF, found via [`_pdf_peaks`](@ref). Taking the outer peaks (not the two
tallest) is essential because the PDF is often TRIMODAL: a third peak appears AT
``T_{\\mathrm{mix}}`` itself (the mixing layer is a distinct thermal population),
and a tallest-pair reduction could return cold + mixing instead of cold + hot.

`method = :volume` (default) is the robust choice for locating the two stable
phases (the hot phase is volume-filling, the cold phase dense). The mixing-layer
peak is most prominent in `method = :mass`; pass that to recover it as `T_mid`
for an empirical cross-check against the predicted ``T_{\\mathrm{mix}}``.

# Returns (all in CODE units; `NaN` if fewer than two phase peaks)
- `T_mix`  — predicted mixing temperature ``\\sqrt{T_{\\mathrm{cold}} T_{\\mathrm{hot}}}``.
- `T_cold`, `T_hot` — the outer (stable-phase) peak temperatures.
- `T_mid`  — the MEASURED central peak nearest ``T_{\\mathrm{mix}}`` in log space
  if the PDF is trimodal, else `NaN` (an empirical estimate of the mixing
  temperature, to compare with the predicted `T_mix`).
"""
function mixing_layer_temperature(params, athdf_data::Dict;
                                  method::Symbol = :volume, num_bins::Int = 96)
    T0 = params.T0
    bin_centres, pdf = temp_pdf(params, athdf_data, 1e-3 * T0, 1e2 * T0;
                                method = method, num_bins = num_bins)
    peaks, _ = _pdf_peaks(bin_centres, pdf)
    length(peaks) < 2 && return (T_mix = NaN, T_cold = NaN, T_hot = NaN, T_mid = NaN)

    T_cold = Float64(bin_centres[peaks[1]])
    T_hot  = Float64(bin_centres[peaks[end]])
    T_mix  = sqrt(T_cold * T_hot)

    # Measured central peak: the interior peak closest to T_mix in log space.
    T_mid = NaN
    if length(peaks) >= 3
        lm   = log10(T_mix)
        mids = peaks[2:end-1]
        T_mid = Float64(bin_centres[mids[argmin([abs(log10(bin_centres[i]) - lm) for i in mids])]])
    end
    return (T_mix = T_mix, T_cold = T_cold, T_hot = T_hot, T_mid = T_mid)
end

"""
    cell_gradient_mag(F; logscale = true) → Array{Float64,3}

Per-CELL gradient magnitude of a 3-D field via periodic central differences
(`circshift`-based). With `logscale = true`
(default) it differences ``\\log_{10}F`` and the result is in **dex per cell**
(``|\\nabla \\log_{10} F|\\,\\Delta x`` for a unit cell), i.e. the local change
in decades across one resolution element; this is the natural, resolution-
relative, scale-free measure of how sharply a multiplicatively-varying field
(like temperature, which spans cold ≈ 0.02 T₀ to hot ≈ 40 T₀) transitions.

Used by [`filament_skin_mask`](@ref) to locate the cold/hot interface: the
temperature transition is steep (≳ 1 dex/cell) only in the thin boundary layer
between phases and near-zero inside the isothermal cold cores and hot bulk.
Crucially it is a THERMODYNAMIC field, independent of the magnetic dissipation
``\\eta J^2`` being tested — so using it to define the "skin" keeps the
heating-concentration test non-circular (unlike, say, ``|\\nabla \\mathbf B|``,
which is essentially ``J`` itself).
"""
function cell_gradient_mag(F::AbstractArray; logscale::Bool = true)
    G = logscale ? log10.(Float64.(F)) : Float64.(F)
    gx = (circshift(G, (-1, 0, 0)) .- circshift(G, (1, 0, 0))) ./ 2
    gy = (circshift(G, (0, -1, 0)) .- circshift(G, (0, 1, 0))) ./ 2
    gz = (circshift(G, (0, 0, -1)) .- circshift(G, (0, 0, 1))) ./ 2
    return sqrt.(gx.^2 .+ gy.^2 .+ gz.^2)
end

"""
    _gradient_hist(g; num_bins = 80) → (centres, counts, peaks)

Log-spaced histogram of the strictly-positive per-cell gradients `g` (dex/cell),
for the decision-page display (`plot_gradient_decision` in `skin_analysis.jl`).
`centres`/`counts` are the bins; `peaks` are the significant modes (ascending in
`g`, via [`_pdf_peaks`](@ref)) so the high-gradient (sharp-interface) mode can be
annotated. Returns empty vectors if `g` has no positive finite entries.

Note: the interface THRESHOLD itself is NOT taken from this histogram. The
gradient distribution is not cleanly bimodal — it is a dominant low-gradient
(smooth-turbulence) population plus a broad high-gradient (interface) population,
with no well-defined valley — so [`filament_skin_mask`](@ref) sets the threshold
PHYSICALLY from the phase contrast instead (τ = Δ/`transition_cells`, see there).
"""
function _gradient_hist(g::AbstractArray; num_bins::Int = 80)
    gpos = Float64[]
    @inbounds for v in g
        (v > 0 && isfinite(v)) && push!(gpos, Float64(v))
    end
    isempty(gpos) && return (centres = Float64[], counts = Float64[], peaks = Int[])
    glo = max(minimum(gpos), 1e-4)
    ghi = maximum(gpos) * 1.0001
    ghi <= glo && return (centres = Float64[], counts = Float64[], peaks = Int[])

    centres, log_min, dlog = _logbins(glo, ghi, num_bins)
    H = zeros(Float64, num_bins)
    @inbounds for v in gpos
        v < glo && continue
        i = clamp(floor(Int, (log10(v) - log_min) / dlog) + 1, 1, num_bins)
        H[i] += 1.0
    end
    peaks, _ = _pdf_peaks(centres, H)
    return (centres = centres, counts = H, peaks = peaks)
end

"""
    filament_skin_mask(params, athdf_data; T_cut = nothing, method = :gradient,
                       side = :both, grad_thresh = :auto, neighborhood = 2,
                       mixing_width = 0.5) → NamedTuple

Split the box into four disjoint, box-tiling cell populations — `core`, `rim`,
`sheath`, `bulk` — using one of two physically-motivated criteria for the
filament "skin" (the `interface` = `rim ∪ sheath`).

# Methods (`method`)

**`:gradient` (default) — SPATIAL interface.**
The η J²/(n_e n_H Λ) maps show the heating hugs thin shells tracing the filament
outlines: the cold/hot *interface* (current sheets), NOT the cold filament body
(dense, strongly cooling → dark in the ratio map). A pure temperature cut grabs
the wrong cells, and — since filaments are only a few cells thick — a cold-side
morphological skin just reproduces the whole cold phase. So the interface is
found as cells with a steep TEMPERATURE gradient,
`cell_gradient_mag(T) > grad_thresh`, that also lie within `neighborhood` cells
of the cold phase (`dilate(cold, neighborhood)`, so generic hot-turbulence
gradients far from filaments are excluded). Using the thermodynamic gradient
(not `|∇B|`) keeps the test non-circular w.r.t. `η J² = η|∇×B|²`.

The threshold is set PHYSICALLY, not from the gradient histogram. That histogram
is NOT cleanly bimodal — it is a dominant low-gradient (smooth-turbulence)
population plus a broad high-gradient (interface) population with no well-defined
valley — so a "valley" cut is ill-posed. Instead, since `cell_gradient_mag`
gives ``g \\approx \\Delta / N`` for a cold→hot transition of contrast
``\\Delta = \\log_{10}(T_{\\mathrm{hot}}/T_{\\mathrm{cold}})`` spread over ``N``
cells, we set
```math
\\tau = \\Delta \\,/\\, \\texttt{transition\\_cells},
```
i.e. a cell is "interface" iff the cold→hot contrast would be traversed within
≤ `transition_cells` resolution elements there — a genuine sharp phase boundary,
not a gradual turbulent gradient. The sharpest (≈ 2-cell) transitions form the
high-gradient peak at ``\\Delta/2``; `transition_cells = 4` puts the cut just
below it. ``\\Delta`` is measured per snapshot from the phase peaks
([`mixing_layer_temperature`](@ref)). Pass `grad_thresh = <number>` to override
with a fixed cut in dex/cell. Populations:
`core = cold ∧ ¬interface`, `rim = cold ∧ interface` (cold outer layer / Hα
candidate), `sheath = ¬cold ∧ interface` (warm current sheet), `bulk = ¬cold ∧ ¬interface`.

**`:mixing` — THERMAL mixing layer (uses the T_mix prior).**
The temperature PDF is trimodal: besides the cold and hot stable phases, a third
peak sits at the turbulent-mixing-layer temperature
``T_{\\mathrm{mix}} = \\sqrt{T_{\\mathrm{cold}} T_{\\mathrm{hot}}}``
(Begelman & Fabian 1990; [`mixing_layer_temperature`](@ref)). This method selects
that mixing layer directly as a log-SYMMETRIC temperature band centred on
``T_{\\mathrm{mix}}``:
```math
T_{\\mathrm{mix}}\\,10^{-\\Delta} \\le T \\le T_{\\mathrm{mix}}\\,10^{+\\Delta},
\\qquad \\Delta = \\tfrac{1}{2}\\,\\texttt{mixing\\_width}\\,\\log_{10}(T_{\\mathrm{hot}}/T_{\\mathrm{cold}}).
```
`mixing_width = 0.5` (default) makes the band the central HALF (in log T) of the
cold→hot range. Populations are a 3-phase thermal split, with the mixing layer
itself bisected at ``T_{\\mathrm{mix}}``:
`core = T < lo` (cold phase), `rim = lo ≤ T < T_mix` (cooler mixing),
`sheath = T_mix ≤ T ≤ hi` (warmer mixing), `bulk = T > hi` (hot phase).
This is the thermodynamic counterpart of `:gradient`: it isolates gas AT the
mixing temperature rather than gas at a spatial gradient.

In both methods `core ∪ rim ∪ sheath ∪ bulk = everything` (fractions sum to
100%), and `interface = rim ∪ sheath` is the skin.

# `side` selects which mask is returned as `skin`
- `:both` (default) — `interface` (`rim ∪ sheath`). `:cold`/`:inner` → `rim`;
  `:hot`/`:outer` → `sheath`.

# Keyword Arguments
- `T_cut` — cold/hot threshold [code units]; `nothing` ⇒ auto. Used by
  `:gradient` only (`:mixing` derives its bands from `T_mix`).
- `grad_thresh = :auto`, `neighborhood = 2`, `transition_cells = 4` —
  `:gradient` parameters (`:auto` ⇒ τ = Δ/`transition_cells`).
- `mixing_width = 0.5` — `:mixing` band width as a fraction of the cold→hot log range.

# Returns
NamedTuple of `BitArray{3}` masks plus scalars: `skin` (per `side`), `rim`,
`sheath`, `core`, `bulk`, `cold`, `interface`, `T_cut` (code units),
`grad_thresh` (dex/cell; `NaN` for `:mixing`), `T_mix` (code units; `NaN` for
`:gradient`).
"""
function filament_skin_mask(params, athdf_data::Dict;
                            T_cut::Union{Nothing,Real} = nothing,
                            method::Symbol = :gradient,
                            side::Symbol   = :both,
                            grad_thresh::Union{Symbol,Real} = :auto,
                            neighborhood::Int = 2,
                            transition_cells::Real = 4,
                            mixing_width::Real = 0.5)

    method in (:gradient, :mixing) ||
        error("Unknown method :$method. Supported: :gradient (default), :mixing.")
    # Accept :inner/:outer as aliases for the cold/hot side of the interface.
    side = side === :inner ? :cold : side === :outer ? :hot : side
    side in (:both, :cold, :hot) ||
        error("Unknown side :$side. Supported: :both (default), :cold (:inner), :hot (:outer).")

    T_field  = temperature(athdf_data["rho"], athdf_data["press"])
    τ_used   = NaN
    Tmix_used = NaN

    if method == :gradient
        neighborhood >= 1 || error("neighborhood must be ≥ 1, got $neighborhood")
        Tc   = isnothing(T_cut) ? phase_threshold(params, athdf_data) : Float64(T_cut)
        cold = T_field .< Tc
        g    = cell_gradient_mag(T_field; logscale = true)          # dex/cell
        # Threshold from the phase contrast: τ = Δ/transition_cells (see docstring).
        if grad_thresh === :auto
            transition_cells > 0 || error("transition_cells must be > 0, got $transition_cells")
            mlt = mixing_layer_temperature(params, athdf_data; method = :volume)
            (isnan(mlt.T_cold) || isnan(mlt.T_hot)) &&
                error("filament_skin_mask(:gradient): cannot measure the cold/hot phase " *
                      "contrast for the automatic threshold; pass grad_thresh explicitly.")
            τ = log10(mlt.T_hot / mlt.T_cold) / transition_cells
        else
            τ = Float64(grad_thresh)
        end
        near      = _dilate_periodic(cold; niter = neighborhood)    # within N cells of a filament
        interface = (g .> τ) .& near
        core   = cold   .& .!interface     # shielded cold interior
        rim    = cold   .& interface       # cold side of the interface (Hα candidate)
        sheath = .!cold .& interface       # warm/hot side (current-sheet / mixing layer)
        bulk   = .!cold .& .!interface     # hot turbulent interior
        τ_used = τ
    else  # :mixing — log-symmetric temperature band around T_mix
        mlt = mixing_layer_temperature(params, athdf_data; method = :volume)
        isnan(mlt.T_mix) &&
            error("filament_skin_mask(:mixing): temperature PDF has < 2 phase peaks; " *
                  "cannot locate the mixing temperature.")
        T_mix    = mlt.T_mix
        half_dex = 0.5 * mixing_width * (log10(mlt.T_hot) - log10(mlt.T_cold))
        lo = T_mix * 10.0^(-half_dex)
        hi = T_mix * 10.0^( half_dex)
        core   = T_field .< lo                                   # cold phase
        rim    = (T_field .>= lo)    .& (T_field .< T_mix)       # cooler half of mixing layer
        sheath = (T_field .>= T_mix) .& (T_field .<= hi)         # warmer half of mixing layer
        bulk   = T_field .> hi                                   # hot phase
        interface = rim .| sheath
        cold   = core                                            # cold phase = below the band
        Tc     = lo
        Tmix_used = T_mix
    end

    skin = side == :cold ? rim :
           side == :hot  ? sheath :
                           interface   # :both

    return (skin = skin, rim = rim, sheath = sheath, core = core, bulk = bulk,
            cold = cold, interface = interface, T_cut = Tc,
            grad_thresh = τ_used, T_mix = Tmix_used)
end

"""
    apply_mask(field, mask; fillvalue = NaN) → Array{Float64}

Copy `field` with every cell OUTSIDE `mask` replaced by `fillvalue` — for
displaying masked structures in colour maps (Makie heatmaps render `NaN` as
`nan_color`, transparent by default).

For STATISTICS use Boolean indexing (`field[mask]`) instead — it returns a
flattened 1-D vector of just the selected cells (shape NOT preserved), which is
what the reductions want, and it sidesteps the binning kernels
(`_bin_accumulate!` & friends), which do not guard against `NaN`. `apply_mask`
is the display counterpart: it keeps the original shape via broadcast `ifelse`.

# Arguments
- `field`: real-valued array (any dimensionality).
- `mask`:  Boolean array of the same size; `true` = keep.

# Keyword Arguments
- `fillvalue = NaN`: value assigned outside the mask.

# Returns
- `Array{Float64}` of the same size as `field`.
"""
function apply_mask(field::AbstractArray{<:Real}, mask::AbstractArray{Bool};
                    fillvalue::Real = NaN)
    size(field) == size(mask) ||
        error("apply_mask: size mismatch — field $(size(field)) vs mask $(size(mask)).")
    return ifelse.(mask, Float64.(field), Float64(fillvalue))
end

# Per-cell Ohmic/cooling fields & masked histogram reductions (skin analysis)

"""
    ohmic_cooling_fields(params, athdf_data, cool_table) → NamedTuple

Per-cell Ohmic-heating and radiative-cooling fields in cgs, using EXACTLY the
definitions of [`avg_heat_cool_frac`](@ref) / [`avg_ohm`](@ref) /
[`avg_Edot_cool`](@ref) — one place that builds the cell-level heating/cooling
quantities, so the colour maps (`skin_analysis.jl`) and the temperature-binned
profiles cannot drift apart.

`ohm` and `J` are READ IN-SITU from the snapshot — `athdf_data["ohmic_heating"]`
(``\\eta J^2`` accumulated by the Athena++ pgen from the staggered face-centred
field during the resistive update) and `athdf_data["current_density"]`
(``|\\mathbf J| = |\\nabla\\times\\mathbf B|``) — NOT recomputed here from the
cell-centred `Bcc`. This matches `avg_ohm`/`avg_heat_cool_frac` and is more
accurate than a post-processed curl. Only the cooling denominator ``n_e n_H\\Lambda(T)``
is built in post-processing from the table (the in-situ `"cooling"` field is the
NET Townsend Edot including the uniform heating term, not the pure radiative
loss the ratio needs).

Returns 3-D `Array{Float64}` fields (same shape as the snapshot):
- `ohm`        — Ohmic heating rate ``\\eta J^2`` (in-situ)          [erg cm⁻³ s⁻¹]
- `cool`       — volumetric cooling rate ``n_e n_H \\Lambda(T)``     [erg cm⁻³ s⁻¹]
- `ratio`      — ``\\eta J^2 / (n_e n_H \\Lambda)``                      [dimensionless]
- `visc`       — viscous heating rate ``2\\rho\\nu S_{ij}S_{ij}`` (in-situ) [erg cm⁻³ s⁻¹]
- `visc_ratio` — ``\\Phi_{\\rm visc} / (n_e n_H \\Lambda)``              [dimensionless]
- `J`          — current-density magnitude (in-situ)                [code units]
- `Lambda`     — ``\\Lambda(T)`` per cell                            [erg cm³ s⁻¹]
- `n_cgs`      — total number density                                [cm⁻³]
- `T_cgs`      — temperature                                         [K]

`J`, `Lambda`, `n_cgs`, and `T_cgs` are returned so callers can build further
diagnostics (``|J|`` maps, the ``T/T_0`` axis, ``t_{\\rm cool}``) without
re-reading or re-interpolating.

The cgs conversion of ``\\eta J^2`` is the single factor
`units.pres_cgs / units.time_cgs` (matches `unit_gam` in `resistive_TI.cpp`);
``\\Lambda(T)`` is interpolated cell-by-cell at ``T_{\\rm cgs}`` via
[`interp_cool_table`](@ref). ``\\Lambda>0`` and ``n>0`` always, so `cool>0`;
cells with ``J=0`` give `ohm = ratio = 0` (the off-scale, no-heating background
that the log-scaled histograms skip).
"""
function ohmic_cooling_fields(params, athdf_data::Dict, cool_table::Dict)
    units  = params.units
    T_code = temperature(athdf_data["rho"], athdf_data["press"])
    T_cgs  = Float64.(T_code) .* units.temp_cgs

    J   = athdf_data["current_density"]                                    # |J| [code units]
    ohm = athdf_data["ohmic_heating"] .* (units.pres_cgs / units.time_cgs) # erg cm⁻³ s⁻¹
    # In-situ viscous heating 2ρν S_ij S_ij (code units, from the pgen) → cgs via the SAME
    # unit_pres/unit_time prefactor as η J² (matches avg_visc_heat). Lets callers form the
    # viscous-heating/cooling ratio against the identical n_e n_H Λ denominator as the Ohmic one.
    visc = athdf_data["viscous_heating"] .* (units.pres_cgs / units.time_cgs) # erg cm⁻³ s⁻¹

    n_cgs  = Float64.(athdf_data["rho"]) .* units.n_cgs                   # cm⁻³
    Lambda = Array{Float64}(undef, size(T_cgs))
    # Hoist dictionary lookups out of the billion-cell loop at 1024³.
    T_tab = cool_table["T"]::Vector{Float64}
    Lam_tab = cool_table["Lambda"]::Vector{Float64}
    @inbounds for i in eachindex(T_cgs)
        Lambda[i] = interp_cool_table(T_tab, Lam_tab, T_cgs[i])
    end
    cool       = cooling_rate_cgs.(n_cgs, Lambda)                         # n_e n_H Λ [erg cm⁻³ s⁻¹]
    ratio      = ohm  ./ cool                                             # η J²    / (n_e n_H Λ)
    visc_ratio = visc ./ cool                                            # Φ_visc / (n_e n_H Λ)

    return (ohm = ohm, cool = cool, ratio = ratio, visc = visc, visc_ratio = visc_ratio,
            J = J, Lambda = Lambda, n_cgs = n_cgs, T_cgs = T_cgs)
end

"""
    _log_range(vals; q_lo = 0.01, q_hi = 1.0) → (lo, hi)

Decade-aligned positive range for a log-scaled axis. `lo` is the decade floor of
the `q_lo` quantile and `hi` the decade ceiling of the `q_hi` quantile of the
strictly-positive, finite entries of `vals`. Using quantiles rather than the raw
min/max stops a handful of outlier cells (e.g. hot, dilute cells where
``n_e n_H\\Lambda \\to 0`` blows up ``\\eta J^2/(n_e n_H\\Lambda)``) from stretching the
range over many near-empty decades; `q_hi = 1.0` keeps the true maximum. Returns
`(1.0, 10.0)` when `vals` has no positive finite entries.
"""
function _log_range(vals::AbstractVector; q_lo::Real = 0.01, q_hi::Real = 1.0)
    pos = Float64[]
    @inbounds for v in vals
        (v > 0 && isfinite(v)) && push!(pos, Float64(v))
    end
    isempty(pos) && return (1.0, 10.0)
    hi_val = q_hi >= 1.0 ? maximum(pos) : quantile(pos, q_hi)
    lo = 10.0^floor(log10(quantile(pos, q_lo)))
    hi = 10.0^ceil(log10(hi_val))
    hi <= lo && (hi = lo * 10.0)
    return (lo, hi)
end

"""
    log_hist(field, lo, hi; num_bins = 64, mask = nothing, weights = nothing)
        → (edges, centres, counts, dlog)

Weighted 1-D histogram in `num_bins` logarithmic bins over `[lo, hi]`. Cells
with `field ≤ 0` or outside `[lo, hi]` are skipped; with `mask` given, only
`mask`-true cells contribute; `weights` (same shape as `field`) supplies the
per-cell weight (default `1` ⇒ a plain cell count, e.g. pass `rho` for a
mass-weighted distribution). Returns the bin `edges` (length `num_bins+1`),
geometric-mean `centres`, accumulated `counts`, and the log₁₀ bin width `dlog`
(so `counts ./ (sum(counts)*dlog)` is the normalised ``df/d\\log_{10}``).
"""
function log_hist(field::AbstractArray, lo::Real, hi::Real;
                  num_bins::Int = 64,
                  mask::Union{Nothing,AbstractArray} = nothing,
                  weights::Union{Nothing,AbstractArray} = nothing)
    centres, log_min, dlog = _logbins(lo, hi, num_bins)
    edges = 10.0 .^ range(log10(lo), log10(hi); length = num_bins + 1)

    f = vec(field)
    m = isnothing(mask)    ? nothing : vec(mask)
    w = isnothing(weights) ? nothing : vec(weights)
    counts = zeros(Float64, num_bins)
    @inbounds for k in eachindex(f)
        (m !== nothing && !m[k]) && continue
        x = Float64(f[k])
        (x <= 0.0 || x < lo || x > hi) && continue
        idx = clamp(floor(Int, (log10(x) - log_min) / dlog) + 1, 1, num_bins)
        counts[idx] += w === nothing ? 1.0 : Float64(w[k])
    end
    return (edges = edges, centres = centres, counts = counts, dlog = dlog)
end

"""
    phase_histogram_2d(x_field, y_field, x_lo, x_hi, y_lo, y_hi;
                       nx = 110, ny = 110, mask = nothing)
        → (x_centres, y_centres, H, n_clipped, n_x_low, n_x_high, n_y_low, n_y_high)

2-D cell-count histogram on a log–log grid: `H[i, j]` is the number of cells
whose `x_field` falls in x-bin `i` and `y_field` in y-bin `j` (so it pairs with
a Makie `heatmap!(x_centres, y_centres, H)`). Cells with a non-positive `x` or
`y` (e.g. zero Ohmic heating) are skipped silently — they are the off-scale
background, not data. Cells that are positive but fall OUTSIDE
`[x_lo, x_hi] × [y_lo, y_hi]` are tallied in `n_clipped`, so the caller can warn
rather than silently lose either tail. Per-bound counters identify the crossed
bounds; a cell outside both axes appears in two counters but only once in
`n_clipped`. With `mask` given, only
`mask`-true cells are histogrammed — used to overlay the filament-skin
sub-population as contours on the full-box phase density.
"""
function phase_histogram_2d(x_field::AbstractArray, y_field::AbstractArray,
                            x_lo::Real, x_hi::Real, y_lo::Real, y_hi::Real;
                            nx::Int = 110, ny::Int = 110,
                            mask::Union{Nothing,AbstractArray} = nothing)
    size(x_field) == size(y_field) ||
        error("phase_histogram_2d: x/y size mismatch $(size(x_field)) vs $(size(y_field)).")
    x_centres, logx_min, dlogx = _logbins(x_lo, x_hi, nx)
    y_centres, logy_min, dlogy = _logbins(y_lo, y_hi, ny)

    xf = vec(x_field); yf = vec(y_field)
    m  = isnothing(mask) ? nothing : vec(mask)
    H  = zeros(Float64, nx, ny)
    n_clipped = 0
    n_x_low = n_x_high = n_y_low = n_y_high = 0
    @inbounds for k in eachindex(xf)
        (m !== nothing && !m[k]) && continue
        x = Float64(xf[k]); y = Float64(yf[k])
        (x <= 0.0 || y <= 0.0) && continue
        if x < x_lo || x > x_hi || y < y_lo || y > y_hi
            n_clipped += 1
            n_x_low += x < x_lo
            n_x_high += x > x_hi
            n_y_low += y < y_lo
            n_y_high += y > y_hi
            continue
        end
        i = clamp(floor(Int, (log10(x) - logx_min) / dlogx) + 1, 1, nx)
        j = clamp(floor(Int, (log10(y) - logy_min) / dlogy) + 1, 1, ny)
        H[i, j] += 1.0
    end
    return (x_centres = x_centres, y_centres = y_centres, H = H, n_clipped = n_clipped,
            n_x_low = n_x_low, n_x_high = n_x_high, n_y_low = n_y_low, n_y_high = n_y_high)
end

"""
    loglog_fit_hist(x_centres, y_centres, H) → (slope, intercept, n)

Count-weighted least-squares fit of ``\\log_{10} y = \\alpha \\log_{10} x + b`` to a
2-D histogram produced by [`phase_histogram_2d`](@ref) — i.e. the MEASURED power law
``y \\propto x^{\\alpha}`` of a log–log phase diagram (e.g. the field-amplification
index in ``|\\mathbf{B}| \\propto \\rho^{\\alpha}``).

Fitting the histogram rather than the raw cells is deliberate: it is exactly the cloud
that is drawn (cells clipped off the plotted window are excluded either way), and it
costs `nx*ny` operations instead of one `log10` pair per cell — the difference between
milliseconds and a full extra pass over a 1024³ snapshot. Bin discretisation biases the
slope by at most half a bin over the fitted span.

`intercept` is the fitted value at `x = 1` in log₁₀, so `10^intercept` is the natural
anchor for overlaying THEORETICAL reference slopes: pinning them there compares slopes
alone, independently of normalisation.

# Returns
- `(slope, intercept, n)` — `n` is the total weight (cell count) that entered the fit;
  `slope`/`intercept` are `NaN` if fewer than two occupied bins, or if all occupied
  bins share one x-column (no lever arm).
"""
function loglog_fit_hist(x_centres::AbstractVector, y_centres::AbstractVector,
                         H::AbstractMatrix)
    (length(x_centres), length(y_centres)) == size(H) ||
        error("loglog_fit_hist: H is $(size(H)) but centres are $(length(x_centres))×$(length(y_centres)).")
    lx = log10.(x_centres); ly = log10.(y_centres)
    n = 0.0; sx = 0.0; sy = 0.0; sxx = 0.0; sxy = 0.0
    @inbounds for i in eachindex(lx), j in eachindex(ly)
        w = Float64(H[i, j])
        w > 0 || continue
        n   += w
        sx  += w * lx[i];        sy  += w * ly[j]
        sxx += w * lx[i] * lx[i]; sxy += w * lx[i] * ly[j]
    end
    n <= 0 && return (slope = NaN, intercept = NaN, n = 0.0)
    den = n * sxx - sx * sx                      # ∝ weighted variance of log x
    den <= 0 && return (slope = NaN, intercept = NaN, n = n)
    slope = (n * sxy - sx * sy) / den
    return (slope = slope, intercept = (sy - slope * sx) / n, n = n)
end

"""
    heating_above_ratio(ohm, ratio; r_lo = 1e-4, r_hi = 1e2, nbins = 80)
        → (ratio, frac_heat, frac_cell)

THRESHOLD-FREE heating budget: the fraction of the total Ohmic heating power
(and of the cells) contributed by cells whose local heating-to-cooling ratio
``\\eta J^2/(n_e n_H\\Lambda)`` is ≥ each value on a log grid. This answers the
science question "does the heating reach a high enough level relative to cooling"
WITHOUT any interface mask — it is the cumulative (complementary-CDF) form of the
heating-weighted ratio distribution. `frac_heat(x=1)` is the fraction of all
Ohmic heating that occurs where heating already balances cooling; if it is
negligible, the conclusion is mask-independent.

Following the turbulent-mixing-layer / current-sheet literature, where robust
results are stated as continuous conditional/weighted distributions or as
quantities reported AS A FUNCTION of the threshold rather than at one hand-picked
cut (e.g. Zhdankin et al. 2013 demonstrate insensitivity to the current cut;
Ji, Oh & Masterson 2019 use integrated profiles, not cell-by-cell cuts).

# Arguments
- `ohm`:   per-cell Ohmic heating rate ``\\eta J^2`` (any units; only its share matters).
- `ratio`: per-cell ``\\eta J^2/(n_e n_H\\Lambda)`` (dimensionless).

# Returns
- `ratio`     — the log-spaced ratio grid (x-axis).
- `frac_heat` — fraction of total Ohmic power in cells with `ratio ≥ x`.
- `frac_cell` — fraction of cells with `ratio ≥ x`.
"""
function heating_above_ratio(ohm::AbstractArray, ratio::AbstractArray;
                             r_lo::Real = 1e-4, r_hi::Real = 1e2, nbins::Int = 80)
    o = Float64.(vec(ohm))
    r = Float64.(vec(ratio))
    n = length(o)
    tot = sum(o)

    perm = sortperm(r)                 # ascending in ratio
    rs   = r[perm]
    cs   = cumsum(o[perm])             # cs[k] = Ohmic power of the k lowest-ratio cells
    total = cs[end]

    grid = 10.0 .^ range(log10(r_lo), log10(r_hi); length = nbins)
    frac_heat = Vector{Float64}(undef, nbins)
    frac_cell = Vector{Float64}(undef, nbins)
    @inbounds for k in 1:nbins
        idx = searchsortedfirst(rs, grid[k])      # cells idx:n have ratio ≥ grid[k]
        above = idx > n ? 0.0 : total - (idx > 1 ? cs[idx - 1] : 0.0)
        frac_heat[k] = tot > 0 ? above / tot : NaN
        frac_cell[k] = (n - idx + 1) / n
    end
    return (ratio = grid, frac_heat = frac_heat, frac_cell = frac_cell)
end

# Spatial and temperature-conditioned correlations between saved heating fields.

"""
    _tiedrank(x) → Vector{Float64}

Fractional (average-tie) ranks of `x`, so equal values share the mean of the ranks
they span. Used to build Spearman rank correlations on fields with many tied cells.
"""
function _tiedrank(x::AbstractVector{<:Real})
    n = length(x)
    p = sortperm(x)
    r = Vector{Float64}(undef, n)
    i = 1
    @inbounds while i <= n
        j = i
        while j < n && x[p[j + 1]] == x[p[i]]
            j += 1
        end
        avg = (i + j) / 2.0            # mean 1-based rank of the tie block [i, j]
        for k in i:j
            r[p[k]] = avg
        end
        i = j + 1
    end
    return r
end

"""
    _pearson(x, y) → Float64

Pearson correlation coefficient of two equal-length vectors; `NaN` if `length < 2`
or either vector has zero variance.
"""
function _pearson(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    n == length(y) || error("_pearson: length mismatch ($n vs $(length(y))).")
    n < 2 && return NaN
    mx = mean(x); my = mean(y)
    sxy = 0.0; sxx = 0.0; syy = 0.0
    @inbounds for i in 1:n
        dx = Float64(x[i]) - mx; dy = Float64(y[i]) - my
        sxy += dx * dy; sxx += dx * dx; syy += dy * dy
    end
    (sxx <= 0.0 || syy <= 0.0) && return NaN
    return sxy / sqrt(sxx * syy)
end

# Spearman ρ = Pearson on (tied) ranks. Monotone-invariant, so ρ(η J², Φ) equals
# ρ(log η J², log Φ); we therefore rank the raw fields directly.
_spearman(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}) = _pearson(_tiedrank(x), _tiedrank(y))

"""
    _both_positive_pairs(a, b; mask = nothing) → (av, bv)

Aligned 1-D subvectors of the cells where BOTH `a` and `b` are finite and strictly
positive (and `mask`-true where given). Heating fields are correlated in log space,
where non-positive / non-finite cells are undefined, so they are dropped here.
"""
function _both_positive_pairs(a::AbstractArray, b::AbstractArray;
                              mask::Union{Nothing,AbstractArray} = nothing)
    af = vec(a); bf = vec(b)
    m  = isnothing(mask) ? nothing : vec(mask)
    av = Float64[]; bv = Float64[]
    @inbounds for k in eachindex(af, bf)
        (m !== nothing && !m[k]) && continue
        x = Float64(af[k]); y = Float64(bf[k])
        (x > 0.0 && y > 0.0 && isfinite(x) && isfinite(y)) || continue
        push!(av, x); push!(bv, y)
    end
    return av, bv
end

"""
    heating_channel_correlation(ohm, visc; mask = nothing) → NamedTuple

Point-wise (cell-by-cell) correlation between the two heating channels over the
cells where both are finite and positive (optionally restricted to `mask`).

# Returns
- `n`            : number of contributing cells.
- `spearman`     : rank correlation ρ — robust, monotone; the primary co-location number.
- `pearson_log`  : Pearson r of ``(\\log_{10}\\eta J^2,\\ \\log_{10}\\Phi_{\\rm visc})`` — co-variation across decades.
- `median_offset`: median ``\\Phi_{\\rm visc}/(\\eta J^2)`` — the measured multiplicative offset (compare to `Pm`).
- `log10_offset` : ``\\log_{10}`` of that offset.

A high `spearman` together with `median_offset ≈ Pm` is the reconnection-co-location
signature: the channels track each other in space, shifted by the Prandtl factor.
"""
function heating_channel_correlation(ohm::AbstractArray, visc::AbstractArray;
                                     mask::Union{Nothing,AbstractArray} = nothing)
    o, v = _both_positive_pairs(ohm, visc; mask = mask)
    n = length(o)
    n < 2 && return (n = n, spearman = NaN, pearson_log = NaN,
                     median_offset = NaN, log10_offset = NaN)
    dlog = log10.(v) .- log10.(o)                 # log10(Φ_visc / η J²) per cell
    return (n = n, spearman = _spearman(o, v), pearson_log = _pearson(log10.(o), log10.(v)),
            median_offset = 10.0^median(dlog), log10_offset = median(dlog))
end

"""
    correlation_vs_temperature(T_over_T0, ohm, visc, T_lo, T_hi;
                               num_bins = 28, min_count = 200) → NamedTuple

Per-temperature-bin co-location: within each logarithmic ``T/T_0`` bin, the
Spearman ρ between ``\\eta J^2`` and ``\\Phi_{\\rm visc}`` and the median offset
``\\Phi_{\\rm visc}/(\\eta J^2)``, computed over that bin's both-positive cells.
Bins with fewer than `min_count` such cells return `NaN` (too few to correlate).

This is the direct rebuttal to the "viscous heating is larger at filament
temperatures" worry: it shows whether the two channels stay correlated AT THOSE
TEMPERATURES (not just globally) and whether the offset there sits near `Pm`.

Returns `(centres, spearman, median_offset, offset_lo, offset_hi, count)`, each length
`num_bins`. `offset_lo`/`offset_hi` are the 16th/84th-percentile (±1σ) bounds of the
per-cell offset ``\\Phi_{\\rm visc}/\\eta J^2`` in the bin (a scatter band on the median).
"""
function correlation_vs_temperature(T_over_T0::AbstractArray, ohm::AbstractArray,
                                    visc::AbstractArray, T_lo::Real, T_hi::Real;
                                    num_bins::Int = 28, min_count::Int = 200)
    centres, log_min, dlog = _logbins(T_lo, T_hi, num_bins)
    Tv = vec(T_over_T0); ov = vec(ohm); vv = vec(visc)
    obins = [Float64[] for _ in 1:num_bins]
    vbins = [Float64[] for _ in 1:num_bins]
    @inbounds for k in eachindex(Tv, ov, vv)
        t = Float64(Tv[k]); o = Float64(ov[k]); v = Float64(vv[k])
        (t > 0.0 && o > 0.0 && v > 0.0 && isfinite(o) && isfinite(v)) || continue
        (t < T_lo || t > T_hi) && continue
        idx = clamp(floor(Int, (log10(t) - log_min) / dlog) + 1, 1, num_bins)
        push!(obins[idx], o); push!(vbins[idx], v)
    end
    sp  = fill(NaN, num_bins); mo = fill(NaN, num_bins)
    olo = fill(NaN, num_bins); ohi = fill(NaN, num_bins); cnt = zeros(Int, num_bins)
    for i in 1:num_bins
        cnt[i] = length(obins[i])
        cnt[i] < min_count && continue
        sp[i] = _spearman(obins[i], vbins[i])
        dlogr = log10.(vbins[i]) .- log10.(obins[i])          # log10(Φ_visc / η J²) per cell
        q = quantile(dlogr, [0.16, 0.5, 0.84])
        olo[i] = 10.0^q[1]; mo[i] = 10.0^q[2]; ohi[i] = 10.0^q[3]
    end
    return (centres = centres, spearman = sp, median_offset = mo,
            offset_lo = olo, offset_hi = ohi, count = cnt)
end

"""
    correlation_vs_current(J, ohm, visc; nbins = 24, min_count = 200,
                           lo = 0.1, hi = 30.0) → NamedTuple

Co-location CONDITIONED ON CURRENT DENSITY — the diagnostic that isolates the
reconnecting sheets, where the ``\\Phi_{\\rm visc}/\\eta J^2 \\approx \\mathrm{Pm}``
scaling is actually rigorous (at a sheet the viscous strain is the reconnection
outflow shear, ``\\sigma \\sim v_A/\\delta``, while ``J \\sim B/\\delta``). Cells are
binned by ``|J|/J_{\\rm rms}`` (``J_{\\rm rms} = \\sqrt{\\langle J^2\\rangle}``; the
``\\ge`` few-``J_{\\rm rms}`` cells are the current sheets, cf. Zhdankin et al. 2013),
and in each bin we report the median offset ``\\Phi_{\\rm visc}/\\eta J^2`` (±1σ band).

This closes the referee objection that a high GLOBAL correlation could come from both
channels merely co-rising in dense gas: if the offset converges to ``\\mathrm{Pm}`` (and
its scatter narrows) specifically at large ``|J|/J_{\\rm rms}``, the coupling is the sheet
physics, not a density coincidence. `cum_visc`/`cum_ohm` give the fraction of each
channel's TOTAL power emitted above each ``|J|/J_{\\rm rms}`` threshold (the current
sheets' share of the heating) — if the viscous curve tracks the Ohmic one, viscous
heating lives at the sheets too.

(No per-bin Spearman is returned: with UNIFORM resistivity ``\\eta`` the Ohmic field
``\\eta J^2`` is a deterministic function of ``|J|``, so within a narrow ``|J|`` bin it has
no dynamic range and a within-bin rank correlation would be degenerate. The global
rank correlation is [`heating_channel_correlation`](@ref).)

Returns `(centres, median_offset, offset_lo, offset_hi, count, edges,
cum_visc, cum_ohm, J_rms)`. `centres`/`edges` are in units of ``J/J_{\\rm rms}``.
"""
function correlation_vs_current(J::AbstractArray, ohm::AbstractArray, visc::AbstractArray;
                                nbins::Int = 24, min_count::Int = 200,
                                lo::Real = 0.1, hi::Real = 30.0)
    Jf = vec(J); of = vec(ohm); vf = vec(visc)
    J_rms = sqrt(mean(abs2, Float64.(Jf)))
    !(J_rms > 0) && return (centres = Float64[], median_offset = Float64[],
                            offset_lo = Float64[], offset_hi = Float64[], count = Int[],
                            edges = Float64[], cum_visc = Float64[], cum_ohm = Float64[], J_rms = J_rms)
    centres, log_min, dlog = _logbins(lo, hi, nbins)
    obins = [Float64[] for _ in 1:nbins]
    vbins = [Float64[] for _ in 1:nbins]
    # cumulative power above each bin's LOWER edge (current-sheet share of heating)
    pow_v = zeros(Float64, nbins); pow_o = zeros(Float64, nbins)
    tot_v = 0.0; tot_o = 0.0
    @inbounds for k in eachindex(Jf, of, vf)
        o = Float64(of[k]); v = Float64(vf[k])
        (isfinite(o) && isfinite(v) && o >= 0.0 && v >= 0.0) || continue
        tot_v += v; tot_o += o
        x = Float64(Jf[k]) / J_rms
        x > 0.0 || continue
        # cumulative power above each bin's LOWER edge: a cell sits above edges[1..mtop],
        # where mtop counts the lower edges ≤ x (0 if x<lo, nbins if x≥hi — clamped).
        mtop = clamp(floor(Int, (log10(x) - log_min) / dlog) + 1, 0, nbins)
        for m in 1:mtop
            pow_v[m] += v; pow_o[m] += o
        end
        # per-bin correlation buckets: only in-range, strictly-positive both channels
        if lo <= x <= hi && o > 0.0 && v > 0.0
            idx = clamp(floor(Int, (log10(x) - log_min) / dlog) + 1, 1, nbins)
            push!(obins[idx], o); push!(vbins[idx], v)
        end
    end
    mo  = fill(NaN, nbins)
    olo = fill(NaN, nbins); ohi = fill(NaN, nbins); cnt = zeros(Int, nbins)
    for i in 1:nbins
        cnt[i] = length(obins[i])
        cnt[i] < min_count && continue
        q = quantile(log10.(vbins[i]) .- log10.(obins[i]), [0.16, 0.5, 0.84])
        olo[i] = 10.0^q[1]; mo[i] = 10.0^q[2]; ohi[i] = 10.0^q[3]
    end
    edges = 10.0 .^ range(log10(lo), log10(hi); length = nbins + 1)
    cum_v = tot_v > 0 ? pow_v ./ tot_v : fill(NaN, nbins)
    cum_o = tot_o > 0 ? pow_o ./ tot_o : fill(NaN, nbins)
    return (centres = centres, median_offset = mo, offset_lo = olo,
            offset_hi = ohi, count = cnt, edges = edges, cum_visc = cum_v, cum_ohm = cum_o, J_rms = J_rms)
end

"""
    _log10_floored(F) → Array

Element-wise ``\\log_{10}`` of `F`, with non-positive / non-finite cells floored to
the smallest strictly-positive finite value present in `F` (so the result is finite
everywhere without planting an artificial spike far below the data). Shape preserved.
Used to feed the heating fields into the FFT cross-correlation, which needs a finite
value in every cell of the periodic cube.
"""
function _log10_floored(F::AbstractArray)
    fmin = Inf
    @inbounds for v in F
        (v > 0.0 && isfinite(v)) && v < fmin && (fmin = Float64(v))
    end
    isfinite(fmin) || (fmin = 1.0)
    lfloor = log10(fmin)
    return map(v -> (v > 0.0 && isfinite(v)) ? log10(Float64(v)) : lfloor, F)
end

"""
    spatial_cross_correlation(a, b, nx1, nx2, nx3, dx1, dx2, dx3;
                              nbins = 40, max_lag = nothing) → NamedTuple

Radially-averaged normalized spatial cross-correlation of two real fields on a
PERIODIC cube (the simulation's boundary conditions), via the correlation theorem
(one cached FFT pair). Each field is standardized to zero mean / unit variance, so
the zero-lag cross value equals the fields' Pearson correlation and the
auto-correlations start at 1:

```math
C_{ab}(r) = \\frac{\\langle \\hat a(\\mathbf{x})\\,\\hat b(\\mathbf{x}+\\mathbf{r})\\rangle}{\\sigma_a \\sigma_b},
\\qquad \\hat a = a - \\langle a\\rangle ,
```

binned by lag magnitude ``|\\mathbf{r}|`` (nearest periodic image) into `nbins` linear
bins up to `max_lag` (default = half the shortest box side). Pass the LOG heating
fields (see [`_log10_floored`](@ref)) to measure the co-location of the heating
STRUCTURES across decades; the zero-lag value then equals `pearson_log`. A cross-
correlation that tracks the two auto-correlations and decays only on the
resistive / current-sheet scale shows the channels share the SAME small-scale
structures (rather than being two independent fields that merely both rise in the
filaments).

NOTE: because the fields are mean-subtracted on a periodic box,
``\\sum_{\\mathbf r} C(\\mathbf r) = |\\sum_{\\mathbf x}\\hat a|^2/N = 0`` for each
auto/cross pair, so every curve MUST dip slightly negative at large lag by
construction — that crossing is a normalization artefact, not physical
anti-correlation. Read goodness from the small-lag behaviour (near `l_η`), not the
tail. A (near-)constant input returns all-`NaN` (no correlation length defined).

Returns `(r, C_ab, C_aa, C_bb, C0_ab, count)`: lag bin centres `r` (code-length
units), the three radially-averaged correlations, the exact zero-lag cross value,
and the per-bin cell count.
"""
function spatial_cross_correlation(a::AbstractArray, b::AbstractArray,
                                   nx1::Integer, nx2::Integer, nx3::Integer,
                                   dx1::Real, dx2::Real, dx3::Real;
                                   nbins::Int = 40, max_lag::Union{Nothing,Real} = nothing)
    size(a) == (nx1, nx2, nx3) ||
        error("spatial_cross_correlation: a size $(size(a)) ≠ ($nx1, $nx2, $nx3).")
    size(b) == size(a) || error("spatial_cross_correlation: a/b size mismatch.")
    N = nx1 * nx2 * nx3

    Lx1 = nx1 * dx1; Lx2 = nx2 * dx2; Lx3 = nx3 * dx3
    rmax = isnothing(max_lag) ? 0.5 * min(Lx1, Lx2, Lx3) : Float64(max_lag)
    edges = range(0.0, rmax; length = nbins + 1)
    binw  = Float64(edges[2] - edges[1])
    rc    = [0.5 * (edges[m] + edges[m + 1]) for m in 1:nbins]

    # Standardize with the POPULATION std (÷N) so C_ab(0) is exactly the Pearson r.
    am = mean(a); bm = mean(b)
    A = Float64.(a) .- am
    B = Float64.(b) .- bm
    as = sqrt(sum(abs2, A) / N); bs = sqrt(sum(abs2, B) / N)
    # A (near-)constant field has no correlation length — degrade to NaN rather than
    # throw, so one degenerate channel (e.g. an early snapshot with Φ_visc ≡ 0) does
    # not abort a whole multi-panel page. The relative test also rejects a "constant
    # up to round-off" field whose tiny σ would otherwise amplify noise.
    if !(as > 1e-10 * (abs(am) + eps())) || !(bs > 1e-10 * (abs(bm) + eps()))
        @warn "spatial_cross_correlation: a field is (near-)constant; returning NaN."
        nanv = fill(NaN, nbins)
        return (r = rc, C_ab = nanv, C_aa = copy(nanv), C_bb = copy(nanv),
                C0_ab = NaN, count = zeros(Int, nbins))
    end
    A ./= as; B ./= bs

    # Correlation theorem on the periodic cube via a REAL FFT. For real A, B the
    # cross-power conj(Â).*B̂ is exactly the rfft of the (real) cross-correlation, so
    # a single irfft recovers it. This halves every complex array (half-spectrum
    # ComplexF64 ≈ 8.6 GB at 1024³ vs 17.2 GB for the full complex FFT) and removes
    # the forward+inverse full-complex temporaries — the same 1024³ memory blow-up
    # fixed in `turb_spectrum`. `irfft` carries the same 1/N normalization as the old
    # `pfft \\`, so results are bit-for-bit equivalent (validated on random fields).
    rplan  = get_rfft_plan(nx1, nx2, nx3)
    irplan = get_irfft_plan(nx1, nx2, nx3)
    Â = rplan * A
    B̂ = rplan * B
    A = B = nothing                    # free the two full Float64 fields (~2×8.6 GB)
    # `irplan * X` is the normalized inverse (includes 1/N) and OVERWRITES X, so every
    # call is handed a FRESH temporary (never Â/B̂ directly). cc[1,1,1] = Pearson r.
    cc_ab = (irplan * (conj.(Â) .* B̂)) ./ N
    cc_aa = (irplan * ComplexF64.(abs2.(Â))) ./ N
    cc_bb = (irplan * ComplexF64.(abs2.(B̂))) ./ N
    Â = B̂ = nothing

    sum_ab = zeros(Float64, nbins); sum_aa = zeros(Float64, nbins); sum_bb = zeros(Float64, nbins)
    cnt    = zeros(Int, nbins)
    @inbounds for k in 0:nx3 - 1
        dz = min(k, nx3 - k) * dx3; dz2 = dz * dz            # nearest periodic image
        for j in 0:nx2 - 1
            dy = min(j, nx2 - j) * dx2; dyz2 = dz2 + dy * dy
            for i in 0:nx1 - 1
                dxi = min(i, nx1 - i) * dx1
                r   = sqrt(dyz2 + dxi * dxi)
                r > rmax && continue
                idx = clamp(floor(Int, r / binw) + 1, 1, nbins)
                sum_ab[idx] += cc_ab[i + 1, j + 1, k + 1]
                sum_aa[idx] += cc_aa[i + 1, j + 1, k + 1]
                sum_bb[idx] += cc_bb[i + 1, j + 1, k + 1]
                cnt[idx] += 1
            end
        end
    end
    Cab = [cnt[m] > 0 ? sum_ab[m] / cnt[m] : NaN for m in 1:nbins]
    Caa = [cnt[m] > 0 ? sum_aa[m] / cnt[m] : NaN for m in 1:nbins]
    Cbb = [cnt[m] > 0 ? sum_bb[m] / cnt[m] : NaN for m in 1:nbins]
    return (r = rc, C_ab = Cab, C_aa = Caa, C_bb = Cbb, C0_ab = cc_ab[1, 1, 1], count = cnt)
end

"""
    power_overlap_curve(primary, secondary; npts = 300, mask = nothing) → NamedTuple

How concentrated `secondary`'s power is in the cells where `primary` is largest —
the spatial "targeting" statistic. Cells are ranked by `primary` (descending) and
`frac_secondary` is the cumulative fraction of total `secondary` power contained in
the top `frac_cells` fraction of `primary` cells. The companion `frac_self` ranks by
`secondary` itself (the maximum achievable concentration), and the decorrelated
baseline is the diagonal ``\\text{frac\\_secondary} = \\text{frac\\_cells}``: the gap
above it measures co-location. The scalars `top1`/`top5`/`top10` give the fraction of
all `secondary` power located in the strongest 1 / 5 / 10 % of `primary` cells.

With `primary = η J²` (reconnection sites) and `secondary = Φ_visc`, this reads as
"the strongest X % of Ohmic-heating cells host Y % of all the viscous heating". Only
finite, non-negative cells contribute; curves are returned on a log-spaced
`frac_cells` grid of `npts` points.
"""
function power_overlap_curve(primary::AbstractArray, secondary::AbstractArray;
                             npts::Int = 300, mask::Union{Nothing,AbstractArray} = nothing)
    pf = vec(primary); sf = vec(secondary)
    m  = isnothing(mask) ? nothing : vec(mask)
    p = Float64[]; s = Float64[]
    @inbounds for k in eachindex(pf, sf)
        (m !== nothing && !m[k]) && continue
        a = Float64(pf[k]); b = Float64(sf[k])
        (isfinite(a) && isfinite(b) && a >= 0.0 && b >= 0.0) || continue
        push!(p, a); push!(s, b)
    end
    n = length(p)
    (n == 0 || sum(s) <= 0.0) &&
        return (frac_cells = Float64[], frac_secondary = Float64[], frac_self = Float64[],
                top1 = NaN, top5 = NaN, top10 = NaN, n = n)
    tot_s  = sum(s)
    cum_sp = cumsum(s[sortperm(p; rev = true)]) ./ tot_s   # rank cells by primary  (co-location)
    cum_ss = cumsum(sort(s; rev = true)) ./ tot_s          # rank cells by secondary (self / ceiling)
    frac_at(f) = cum_sp[clamp(ceil(Int, f * n), 1, n)]
    grid = 10.0 .^ range(log10(1.0 / n), 0.0; length = npts)
    fc = Float64[]; fsec = Float64[]; fself = Float64[]
    for g in grid
        idx = clamp(ceil(Int, g * n), 1, n)
        push!(fc, idx / n); push!(fsec, cum_sp[idx]); push!(fself, cum_ss[idx])
    end
    return (frac_cells = fc, frac_secondary = fsec, frac_self = fself,
            top1 = frac_at(0.01), top5 = frac_at(0.05), top10 = frac_at(0.10), n = n)
end

"""
    heating_ridge_fit(ohm, visc; nbins = 24, min_count = 50, mask = nothing) → NamedTuple

Robust power-law ridge of the joint ``(\\eta J^2,\\ \\Phi_{\\rm visc})`` cloud, for the
joint-density tool. Bins the cells by ``\\log_{10}\\eta J^2`` and takes the per-bin
16/50/84-percentile of ``\\log_{10}\\Phi_{\\rm visc}`` (median ridge + scatter band),
then fits a straight line to the bin medians (ordinary least squares) to get the
power-law slope ``\\alpha`` and normalization: ``\\Phi_{\\rm visc} = 10^{\\,b}\\,(\\eta
J^2)^{\\alpha}``. A slope ``\\alpha \\approx 1`` with a narrow band means the two
channels are linearly coupled (a fixed multiplicative offset) — the reconnection-
sheet expectation. Median-based, so the heavy intermittent tails do not drag the fit.

Returns `(slope, intercept, x, ymed, ylo, yhi, n)` with `x`, `ymed`, `ylo`, `yhi` in
``\\log_{10}`` units (length `nbins`; under-populated bins are `NaN`).
"""
function heating_ridge_fit(ohm::AbstractArray, visc::AbstractArray;
                           nbins::Int = 24, min_count::Int = 50,
                           mask::Union{Nothing,AbstractArray} = nothing)
    o, v = _both_positive_pairs(ohm, visc; mask = mask)
    n = length(o)
    n < 2 * min_count &&
        return (slope = NaN, intercept = NaN, x = Float64[], ymed = Float64[],
                ylo = Float64[], yhi = Float64[], n = n)
    lo = log10.(o); lv = log10.(v)
    xlo, xhi = quantile(lo, 0.01), quantile(lo, 0.99)         # trim edge spikes
    xhi <= xlo && (xhi = xlo + 1.0)
    w  = (xhi - xlo) / nbins
    xc = [xlo + (i - 0.5) * w for i in 1:nbins]
    buckets = [Float64[] for _ in 1:nbins]
    @inbounds for k in 1:n
        (lo[k] < xlo || lo[k] > xhi) && continue
        idx = clamp(floor(Int, (lo[k] - xlo) / w) + 1, 1, nbins)
        push!(buckets[idx], lv[k])
    end
    ymed = fill(NaN, nbins); ylo = fill(NaN, nbins); yhi = fill(NaN, nbins)
    for i in 1:nbins
        length(buckets[i]) < min_count && continue
        q = quantile(buckets[i], [0.16, 0.5, 0.84])
        ylo[i] = q[1]; ymed[i] = q[2]; yhi[i] = q[3]
    end
    good = findall(isfinite, ymed)
    slope = NaN; intercept = NaN
    if length(good) >= 2
        X = xc[good]; Y = ymed[good]
        xb = mean(X); yb = mean(Y)
        sxx = sum(abs2, X .- xb)
        sxx > 0 && (slope = sum((X .- xb) .* (Y .- yb)) / sxx; intercept = yb - slope * xb)
    end
    return (slope = slope, intercept = intercept, x = xc, ymed = ymed, ylo = ylo, yhi = yhi, n = n)
end

# Synthetic-observable reductions (Cloudy hand-off)

# Percentile levels reported for each window distribution (cell-count, unweighted).
const _CLOUDY_PCT_PROBS = [0.10, 0.25, 0.50, 0.75, 0.90]

"""
    _wmean(Q, w) → Float64

Weighted mean ``\\sum_i w_i Q_i / \\sum_i w_i`` over the 1-D vectors `Q` and `w`,
which are assumed to already be restricted to the cells of interest (e.g. the
masked Hα window). Returns `NaN` if ``\\sum_i w_i \\le 0``. With uniform weights
(``w_i =`` const) this reduces to the plain arithmetic mean, so the volume-weighted
mean over a window is just the mean of the cell values there.
"""
function _wmean(Q::AbstractVector, w::AbstractVector)
    sw  = 0.0
    swq = 0.0
    @inbounds for i in eachindex(Q, w)
        sw  += w[i]
        swq += w[i] * Q[i]
    end
    return sw > 0.0 ? swq / sw : NaN
end

"""
    _pct_summary(Q) → NamedTuple

Unweighted (cell-count) 10/25/50/75/90 percentiles of the non-empty 1-D vector
`Q`, returned as `(p10, p25, p50, p75, p90)`. Each cell counts once — this is the
rank-based companion to the weighted means, and the natural way to enumerate a
handful of representative conditions for a small Cloudy model grid.
"""
function _pct_summary(Q::AbstractVector)
    q = quantile(Q, _CLOUDY_PCT_PROBS)
    return (p10 = q[1], p25 = q[2], p50 = q[3], p75 = q[4], p90 = q[5])
end

"""
    halpha_cloudy_inputs(params, athdf_data, cool_table;
                         T_lo_cgs = 8000.0, T_hi_cgs = 30000.0,
                         X_H = 0.7, n_nH_bins = 16, nsigma = 2)

Reduce one .athdf snapshot to the gas conditions Cloudy needs for the
Hα-emitting layer. Selects cells in the Hα window  T_lo_cgs ≤ T ≤ T_hi_cgs
and returns VOLUMETRIC quantities in cgs — not temperature-binned profiles.

The temperature is used only to (a) select the window and (b) form the
pressure; it is NOT a Cloudy input (Cloudy solves for T itself).

Per-cell fields are built with exactly the same definitions as
[`avg_heat_cool_frac`](@ref): ``\\eta J^2`` is read from the in-situ
`ohmic_heating` field (computed in the pgen) and its cgs conversion is the single
factor `units.pres_cgs / units.time_cgs` (matches `unit_gam` in
`resistive_TI.cpp`). The hydrogen density is
``n_H = X_H\\,\\rho_{\\rm cgs} / m_{\\rm H}`` (``m_{\\rm H} \\approx`` `AMU`); note
this differs from `units.n_cgs`, which is the TOTAL particle density.

Returns a NamedTuple:
  # ---- fiducial anchors (volume- AND mass-weighted) for a single model ----
  nH_vol,  nH_mass   :: hydrogen density n_H            [cm⁻³]   → Cloudy `hden`
  PkB_vol, PkB_mass  :: thermal pressure P/k_B          [K cm⁻³] → constant-pressure runs
  ohm_vol, ohm_mass  :: Ohmic heating η J² (volumetric) [erg cm⁻³ s⁻¹] → Cloudy `hextra`
  T_vol,   T_mass    :: temperature                     [K]      (diagnostic / cross-check only)
  # ---- distributions, for building a small grid of models ----
  nH_pcts, PkB_pcts, ohm_pcts :: NamedTuples (p10,p25,p50,p75,p90) of each (unweighted)
  # ---- joint reduction: MATCHED (n_H, heating) pairs = the model grid ----
  nH_bin_centres                      :: log-spaced n_H bins within the window [cm⁻³]
  ohm_of_nH, ohm_of_nH_lo, ohm_of_nH_hi :: volume-weighted ⟨η J²⟩ (+ ±nσ scatter) in each n_H bin
  # ---- global energy budget (integrated, for the victory condition) ----
  V_window           :: total emitting volume          [cm³]
  M_window           :: total mass                      [g]
  ohm_integrated     :: ∫ η J²  dV over the window      [erg s⁻¹]   (Ohmic heating power)
  cool_integrated    :: ∫ n_e n_H Λ(T) dV over the window [erg s⁻¹]  (radiative-loss power)
  n_cells            :: number of cells in the window   (sample size behind the stats)

# Keyword Arguments
- `T_lo_cgs`, `T_hi_cgs`: Hα window in K (default 8000–30000 K).
- `X_H`: hydrogen mass fraction (default 0.7).
- `n_nH_bins`: number of log-spaced n_H bins for the ⟨η J²⟩ profile (default 16).
- `nsigma`: half-width of the scatter band on ⟨η J²⟩(n_H) (default 2 ≈ 95%).

Empty window (no cells in range) ⇒ scalar fields are `NaN`, percentile fields
are NaN NamedTuples, and the n_H-binned vectors are empty; the integrated budget
fields are still returned (all 0 for an empty window).
"""
function halpha_cloudy_inputs(params, athdf_data, cool_table;
                              T_lo_cgs = 8000.0, T_hi_cgs = 30000.0,
                              X_H = 0.7, n_nH_bins = 16, nsigma = 2)
    units = params.units

    # per-cell physical fields (same definitions as avg_heat_cool_frac)
    T_cgs  = temperature(athdf_data["rho"], athdf_data["press"]) .* units.temp_cgs   # [K]

    # In-situ Ohmic heating η J² (code units) → cgs by the unit_pres/unit_time prefactor.
    ohm    = athdf_data["ohmic_heating"] .* (units.pres_cgs / units.time_cgs)         # [erg cm⁻³ s⁻¹]

    rho_cgs = athdf_data["rho"] .* units.rho_cgs                                      # [g cm⁻³]
    # NOTE: units.n_cgs gives the TOTAL particle density; Cloudy wants HYDROGEN density.
    nH      = X_H .* rho_cgs ./ AMU                                                   # [cm⁻³]
    PkB     = athdf_data["press"] .* units.pres_cgs ./ KB                             # [K cm⁻³]

    # select the Hα window
    mask = (T_cgs .>= T_lo_cgs) .& (T_cgs .<= T_hi_cgs)

    # weights: physical cell volume in cgs, and mass per cell
    dV_cgs = (params.dx1 * params.dx2 * params.dx3) * units.length_cgs^3              # [cm³] per cell
    w_vol  = fill(dV_cgs, size(T_cgs))
    w_mass = rho_cgs .* dV_cgs

    # collapse to the masked subset once; every reduction below works on these
    # Boolean indexing returns 1-D Vector{Float64} subvectors of just the window cells.
    nH_sel  = nH[mask]
    PkB_sel = PkB[mask]
    ohm_sel = ohm[mask]
    T_sel   = T_cgs[mask]
    wv_sel  = w_vol[mask]      # uniform (= dV_cgs) ⇒ volume-weighted mean ≡ arithmetic mean
    wm_sel  = w_mass[mask]     # ρ dV
    n_sel   = length(nH_sel)

    # (4) global energy budget — well-defined for any n_sel (empty ⇒ 0)
    V_window       = n_sel * dV_cgs                 # [cm³]
    M_window       = sum(wm_sel)                    # [g]
    ohm_integrated = sum(ohm_sel) * dV_cgs          # ∫ η J² dV   [erg s⁻¹]

    # Radiative-loss companion ∫ n_e n_H Λ(T) dV over the same window [erg s⁻¹], via
    # cooling_rate_cgs (the Townsend-solver convention, same as avg_Edot_cool). n_tot_sel is
    # the TOTAL number density ρ_code·units.n_cgs; cooling_rate_cgs folds in the n_e n_H
    # factor. Only consumer of cool_table.
    n_tot_sel = athdf_data["rho"][mask] .* units.n_cgs                               # [cm⁻³]
    cool_integrated = 0.0
    @inbounds for i in 1:n_sel
        Λ_i = interp_cool_table(cool_table, Float64(T_sel[i]); column = "Lambda")
        cool_integrated += cooling_rate_cgs(n_tot_sel[i], Λ_i)
    end
    cool_integrated *= dV_cgs

    # empty window: nothing to summarise; return NaN/empty so callers don't crash
    if n_sel == 0
        @warn "halpha_cloudy_inputs: no cells in Hα window [$(T_lo_cgs), $(T_hi_cgs)] K; returning NaNs."
        nan_pct = (p10 = NaN, p25 = NaN, p50 = NaN, p75 = NaN, p90 = NaN)
        return (nH_vol = NaN, nH_mass = NaN, PkB_vol = NaN, PkB_mass = NaN,
                ohm_vol = NaN, ohm_mass = NaN, T_vol = NaN, T_mass = NaN,
                nH_pcts = nan_pct, PkB_pcts = nan_pct, ohm_pcts = nan_pct,
                nH_bin_centres = Float64[], ohm_of_nH = Float64[],
                ohm_of_nH_lo = Float64[], ohm_of_nH_hi = Float64[],
                V_window = V_window, M_window = M_window,
                ohm_integrated = ohm_integrated, cool_integrated = cool_integrated,
                n_cells = n_sel)
    end

    # (1) volume- AND mass-weighted means over the window
    nH_vol  = _wmean(nH_sel,  wv_sel);  nH_mass  = _wmean(nH_sel,  wm_sel)
    PkB_vol = _wmean(PkB_sel, wv_sel);  PkB_mass = _wmean(PkB_sel, wm_sel)
    ohm_vol = _wmean(ohm_sel, wv_sel);  ohm_mass = _wmean(ohm_sel, wm_sel)
    T_vol   = _wmean(T_sel,   wv_sel);  T_mass   = _wmean(T_sel,   wm_sel)

    # (2) unweighted percentiles of the window distribution
    nH_pcts  = _pct_summary(nH_sel)
    PkB_pcts = _pct_summary(PkB_sel)
    ohm_pcts = _pct_summary(ohm_sel)

    # (3) volume-weighted ⟨η J²⟩ binned in log n_H, with ±nσ scatter band
    # Identical machinery to avg_ohm, but the independent variable is n_H, not T,
    # and the bin range is taken from the window's own n_H span.
    nH_lo, nH_hi = extrema(nH_sel)
    if nH_hi > nH_lo
        nH_bin_centres, log_nH_min, dlog_nH = _logbins(nH_lo, nH_hi, n_nH_bins)
        sum_Q  = zeros(Float64, n_nH_bins); sum_W   = zeros(Float64, n_nH_bins)
        sum_lQ = zeros(Float64, n_nH_bins); sum_lQ2 = zeros(Float64, n_nH_bins)
        _bin_accumulate_with_scatter!(sum_Q, sum_W, sum_lQ, sum_lQ2,
                                      nH_sel, ohm_sel, wv_sel,
                                      nH_lo, nH_hi, log_nH_min, dlog_nH, n_nH_bins)
        ohm_of_nH = [w > 0.0 ? q / w : NaN for (q, w) in zip(sum_Q, sum_W)]
        ohm_of_nH_lo, ohm_of_nH_hi = _scatter_bounds_log(ohm_of_nH, sum_W, sum_lQ, sum_lQ2; nsigma = nsigma)
    else
        @warn "halpha_cloudy_inputs: degenerate n_H range in window (all cells equal); skipping n_H binning."
        nH_bin_centres = fill(NaN, n_nH_bins)
        ohm_of_nH      = fill(NaN, n_nH_bins)
        ohm_of_nH_lo   = fill(NaN, n_nH_bins)
        ohm_of_nH_hi   = fill(NaN, n_nH_bins)
    end

    return (nH_vol = nH_vol, nH_mass = nH_mass,
            PkB_vol = PkB_vol, PkB_mass = PkB_mass,
            ohm_vol = ohm_vol, ohm_mass = ohm_mass,
            T_vol = T_vol, T_mass = T_mass,
            nH_pcts = nH_pcts, PkB_pcts = PkB_pcts, ohm_pcts = ohm_pcts,
            nH_bin_centres = nH_bin_centres,
            ohm_of_nH = ohm_of_nH, ohm_of_nH_lo = ohm_of_nH_lo, ohm_of_nH_hi = ohm_of_nH_hi,
            V_window = V_window, M_window = M_window,
            ohm_integrated = ohm_integrated, cool_integrated = cool_integrated,
            n_cells = n_sel)
end

"""
    cube_halpha_luminosity(params, athdf_data, jHa_of_nH;
                           T_lo_cgs = 8000.0, T_hi_cgs = 30000.0, X_H = 0.7,
                           nH_grid_lo = nothing, nH_grid_hi = nothing, n_nH_bins = 40)

Integrate a Cloudy Hα-emissivity lookup over the simulation cube.

For every cell in the Hα window (`T_lo_cgs ≤ T ≤ T_hi_cgs`) the hydrogen density
``n_H = X_H\\,\\rho_{\\rm cgs}/m_H`` is formed exactly as in [`halpha_cloudy_inputs`](@ref),
the volume-averaged emissivity ``\\langle j_{\\rm H\\alpha}\\rangle(n_H)`` is read from
`jHa_of_nH` (a closure from `jHalpha_lookup`), and the luminosity is accumulated over
physical cell volume:
```math
L_{\\rm H\\alpha} = \\sum_{\\rm cells} \\langle j_{\\rm H\\alpha}\\rangle(n_{H,\\rm cell})\\; dV_{\\rm cell}.
```
Because ``j_{\\rm H\\alpha}\\propto n_H^2`` (recombination), the integral is dominated by the
densest cells; the returned ``dL/d\\log_{10}n_H`` profile makes that weighting explicit.
If the lookup is clamped (cells outside ``[\\,`nH_grid_lo`, `nH_grid_hi`\\,]``), the clamped
luminosity fraction is reported so coverage gaps are not hidden.

# Returns NamedTuple
- `L_Halpha`              :: total box Hα luminosity            [erg s⁻¹]
- `nH_centres, dL_dlognH` :: ``dL_{\\rm H\\alpha}/d\\log_{10}n_H`` profile [erg s⁻¹ dex⁻¹]
- `n_cells, V_window`     :: window cell count, volume          [-, cm³]
- `nH_min, nH_max`        :: window density range               [cm⁻³]
- `frac_clamped`          :: fraction of ``L_{\\rm H\\alpha}`` from cells outside the lookup range
"""
function cube_halpha_luminosity(params, athdf_data, jHa_of_nH;
                                T_lo_cgs = 8000.0, T_hi_cgs = 30000.0, X_H = 0.7,
                                nH_grid_lo = nothing, nH_grid_hi = nothing,
                                n_nH_bins = 40)
    units   = params.units
    T_cgs   = temperature(athdf_data["rho"], athdf_data["press"]) .* units.temp_cgs
    rho_cgs = athdf_data["rho"] .* units.rho_cgs
    nH      = X_H .* rho_cgs ./ AMU

    mask   = (T_cgs .>= T_lo_cgs) .& (T_cgs .<= T_hi_cgs)
    dV_cgs = (params.dx1 * params.dx2 * params.dx3) * units.length_cgs^3
    nH_sel = nH[mask]
    n_sel  = length(nH_sel)
    n_sel == 0 && return (L_Halpha = 0.0, nH_centres = Float64[], dL_dlognH = Float64[],
                          n_cells = 0, V_window = 0.0, nH_min = NaN, nH_max = NaN, frac_clamped = NaN)

    nH_min, nH_max = extrema(nH_sel)
    glo = isnothing(nH_grid_lo) ? nH_min : Float64(nH_grid_lo)
    ghi = isnothing(nH_grid_hi) ? nH_max : Float64(nH_grid_hi)

    bin_centres, log_min, dlog = _logbins(nH_min, nH_max, n_nH_bins)
    dL = zeros(Float64, n_nH_bins)
    L  = 0.0
    Lclamp = 0.0
    @inbounds for n in nH_sel
        dLi = jHa_of_nH(n) * dV_cgs
        L  += dLi
        (n < glo || n > ghi) && (Lclamp += dLi)
        idx = clamp(floor(Int, (log10(n) - log_min) / dlog) + 1, 1, n_nH_bins)
        dL[idx] += dLi
    end

    return (L_Halpha = L, nH_centres = bin_centres, dL_dlognH = dL ./ dlog,
            n_cells = n_sel, V_window = n_sel * dV_cgs,
            nH_min = nH_min, nH_max = nH_max,
            frac_clamped = L > 0 ? Lclamp / L : NaN)
end

# A 2048³ real grid contains 2^33 cells. Squaring this in Int64 wraps to zero.
fourier_cell_count_squared(N::Integer) = Float64(N)^2

function turbulence_shell_edges(k_min, k_max)
    k_max_safe = k_max * 1.00001
    num_bins = max(1, ceil(Int, 4 * log10(k_max_safe / k_min)))
    return 10 .^ range(log10(k_min), log10(k_max_safe); length=num_bins+1)
end
