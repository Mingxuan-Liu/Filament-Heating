# Derived fields, temperature profiles, and Fourier shell energies.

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

Return a cached complex forward-FFT plan for a Float64 grid. The cache key
includes grid shape and FFTW thread count; set the thread count before creating
or warming plans. A lock serializes plan creation.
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

Return a cached normalized inverse real-FFT plan mapping the ComplexF64
Hermitian half-spectrum to the full real grid. The cache includes grid shape and
FFTW thread count. Execution overwrites the complex input; pass a disposable array.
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

Return rho*|v|^2/3 in code pressure units, using the saved velocity without
subtracting a mean flow. Its isotropic-pressure interpretation applies after averaging.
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

Add coef*(F[i+1]-F[i-1])/(2h) along dim to the preallocated Float64 array D.
Indices wrap periodically, and operands are promoted to Float64 before subtraction.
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

Check periodic summation by parts using the same central derivative on pressure
and velocity. The volume sums of P*div(v) and v*grad(P) should cancel to roundoff.
Neumaier compensated summation limits cancellation error in the global sums.
"""
function compressive_work_sbp(params, athdf_data::Dict)
    press = athdf_data["press"]
    dV    = params.dx1 * params.dx2 * params.dx3

    # A separate let scope avoids boxing the captured array and releases it after the sum.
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

Return the cell-centered curl magnitude using periodic central differences.
This is a cross-check of component orientation, not a replacement for the solver's
saved current or Ohmic heating. Allocates two grid-sized Float64 arrays.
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

Return angular-wavenumber shell centers and shell-summed energies. Supported
fields are :kinetic (velocity, without density weighting), :magnetic, :internal
(internal-energy fluctuations), and :temperature (temperature fluctuations).
Real FFTs restore Hermitian multiplicities and omit the zero mode. With
return_edges=true, also return the angular-wavenumber bin edges. Divide shell
energies by their linear widths when constructing an energy density per wavenumber.
"""
function turb_spectrum(params, athdf_data::Dict, energy::Symbol; return_edges::Bool = false)

    # Refined snapshots determine cell counts; the input deck supplies the unchanged box size.
    # Probe only the field used by the selected energy channel.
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

    # The real transform retains kx >= 0; ky and kz keep their full signed ranges.
    # Convert cycles per code length to angular wavenumber.
    kx = 2π .* rfftfreq(nx1, nx1 / Lx1)   # length nx1÷2+1, all ≥ 0
    ky = 2π .* fftfreq(nx2, nx2 / Lx2)
    kz = 2π .* fftfreq(nx3, nx3 / Lx3)

    # Broadcast 1-D wavenumber vectors into the 3-D half-grid via reshaping.
    # After this, K[i,j,k] = sqrt(kx[i]² + ky[j]² + kz[k]²), size (nx1÷2+1, nx2, nx3).
    kx3d, ky3d, kz3d = reshape(kx, :, 1, 1), reshape(ky, 1, :, 1), reshape(kz, 1, 1, :)
    K = @. sqrt(kx3d^2 + ky3d^2 + kz3d^2)

    # Restore omitted conjugate modes with weight two, except on kx=0 and the
    # even-grid Nyquist plane, which each have weight one.
    nkx = length(kx)
    wx1d = fill(2.0, nkx)
    wx1d[1] = 1.0                        # kx = 0 plane (self-conjugate)
    iseven(nx1) && (wx1d[nkx] = 1.0)     # Nyquist plane (present only for even nx1)
    wx = reshape(wx1d, :, 1, 1)

    # Transform one component at a time so only one ComplexF64 half-spectrum is resident.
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

Collect in-range cell values by logarithmic temperature bin, preserving linear
cell order. A counting pass allocates each bin at its final size before filling it,
avoiding the extra capacity and reallocations of repeated push!.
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

Accumulate weighted sums of Q, log10(Q), and log10(Q)^2 in temperature bins.
Nonpositive Q still contributes to sum_Q and sum_W, but is omitted from the log
sums. Pair these accumulators with _scatter_bounds_log.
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

Return centre*10^(±nsigma*sigma_log10Q), using the weighted log moments.
These bounds describe cell-to-cell scatter, not uncertainty in the mean.
Empty bins and nonpositive or nonfinite centers return NaN bounds.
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

Return temperature-bin centers and a volume- or mass-weighted probability density
per decade of code temperature. Its integral over the selected temperature range
is one; method selects :volume or :mass weighting.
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

Return temperature-bin centers, plasma beta, and cell-scatter bounds.
method=:volume or :mass uses the corresponding weights; :median gives each cell
equal weight and requires an additional cell-sized collection.

mode=:mean_of_ratios aggregates each cell's P/Pmag. mode=:ratio_of_means
aggregates P and Pmag separately before division (medians for method=:median).
Weighted bounds are beta*10^(±nsigma*sigma_log10beta); median bounds use the
Gaussian-equivalent cell percentiles. Empty bins or invalid denominators return NaN.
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

Return temperature-bin centers, mean density, and cell-scatter bounds.
Values are in code density units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean thermal pressure, and cell-scatter bounds.
Values are in code pressure units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean magnetic pressure B^2/2, and cell-scatter bounds.
Values are in code pressure units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean total pressure P+B^2/2, formed cell by cell, and cell-scatter bounds.
Values are in code pressure units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean isotropic ram pressure rho*|v|^2/3, without subtracting a mean flow, and cell-scatter bounds.
Values are in code pressure units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean saved in-situ Ohmic heating, and cell-scatter bounds.
Values are in erg cm^-3 s^-1; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
Saved rates are converted with units.pres_cgs/units.time_cgs.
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

Return temperature-bin centers, mean saved in-situ viscous heating, and cell-scatter bounds.
Values are in erg cm^-3 s^-1; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
Saved rates are converted with units.pres_cgs/units.time_cgs.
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

# Cooling-rate helpers use n_e n_H Λ with the fixed composition in parameters.jl.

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

Return temperature-bin centers, mean radiative cooling n_e*n_H*Lambda(T), evaluated per cell, and cell-scatter bounds.
Values are in erg cm^-3 s^-1; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
Cooling uses the run's table and the fixed composition in parameters.jl.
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

Return temperature-bin centers, mean per-cell cooling time (3/2)*n_tot*k_B*T/(n_e*n_H*Lambda), and cell-scatter bounds.
Values are in seconds; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
Cooling uses the run's table and the fixed composition in parameters.jl.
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

Return temperature-bin centers, rms saved gas speed sqrt(<|v|^2>), without subtracting a mean flow, and cell-scatter bounds.
Values are in code velocity units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, rms Alfvén speed sqrt(<B^2/rho>), and cell-scatter bounds.
Values are in code velocity units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, rms sound speed sqrt(<gamma*P/rho>), and cell-scatter bounds.
Values are in code velocity units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

Return temperature-bin centers, mean local sonic Mach number |v|/sqrt(gamma*P/rho), and cell-scatter bounds.
Values are in dimensionless units; temperature bounds are in code units.
method selects volume or mass weighting. The bounds span the plotted value
times 10^(±nsigma*sigma_log10Q), using the cell-level quantity Q within each bin.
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

"""
    _pdf_peaks(bin_centres, pdf; min_sep_dex = 0.7, peak_frac = 0.01)
        → (peaks::Vector{Int}, pdf_smoothed::Vector{Float64})

Return significant peak indices in ascending temperature order and the smoothed
PDF. Apply a three-bin moving average, identify local maxima, discard peaks below
peak_frac times the tallest peak, and merge peaks closer than min_sep_dex while
retaining the taller one. The outer peaks identify the cold and hot phases even
when an intermediate mode is present.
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


# A 2048³ real grid contains 2^33 cells. Squaring this in Int64 wraps to zero.
fourier_cell_count_squared(N::Integer) = Float64(N)^2

function turbulence_shell_edges(k_min, k_max)
    k_max_safe = k_max * 1.00001
    num_bins = max(1, ceil(Int, 4 * log10(k_max_safe / k_min)))
    return 10 .^ range(log10(k_min), log10(k_max_safe); length=num_bins+1)
end
