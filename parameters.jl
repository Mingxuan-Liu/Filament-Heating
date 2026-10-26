# parameters.jl
# Simulation parameters struct for Athena++ simulations

using CairoMakie

if !@isdefined(_FILE_READER_LOADED)
    include("file_reader.jl")
    const _FILE_READER_LOADED = true
end

# Physical Constants (CGS)
const AMU = 1.6605e-24          # Atomic mass unit [g]
const KB  = 1.380648e-16        # Boltzmann constant [erg/K]
const MU  = 0.6173              # Mean molecular weight (Solar, X=0.7, Z=0.02)

# Composition (must match resistive_TI.cpp / src/cooling/cooling.hpp: X=0.7, fully ionized)
const X_H  = 0.7                 # hydrogen mass fraction
const MU_E = 2.0 / (1.0 + X_H)   # mean mass per electron, fully ionized  ≈ 1.1765
const MU_H = 1.0 / X_H           # mean mass per hydrogen nucleus          ≈ 1.4286

# Historical solver normalization applies dedt_heat_cgs * 1/(MU^2*gamma).
# Use the corrected amplitude for budgets and equilibria; preserve nominal
# athinput values separately. The maintained runs use gamma = 5/3.
const HEATING_APPLIED_FACTOR = 1.0 / (MU^2 * (5.0 / 3.0))   # ≈ 1.5746

# Floor zero transport coefficients for finite dimensionless-number estimates.
# Values at or below this floor retain the Ideal label.
const IDEAL_DIFFUSIVITY = 1.0e-10

"""
    is_ideal_diffusivity(x) → Bool

`true` when a diffusion coefficient is effectively zero — ν/η floored to
`IDEAL_DIFFUSIVITY` on read, or a genuine 0. Callers use it to print/label the run as
"Ideal" instead of the floored `1×10⁻¹⁰`.
"""
is_ideal_diffusivity(x::Real) = x <= IDEAL_DIFFUSIVITY

"""
    require_float(raw, key, filename) → Float64

Fetch numeric athinput parameter `key` from the parsed dict `raw` as a `Float64`.

`read_athinput` returns any value it cannot parse as a number as a raw `String`. Athena++'s
own parser, by contrast, silently *truncates* a malformed numeric literal — e.g. `1.0e-3.5`
(a decimal in the exponent is illegal) is read as `1.0e-3` — so such a typo runs the
simulation at the wrong value AND reaches here as an unparsed `String`. Rather than die with
a cryptic `Float64(::String)`, fail loudly with the file, key, and offending value named.
"""
function require_float(raw::AbstractDict, key::AbstractString, filename::AbstractString)
    haskey(raw, key) || error("athinput parameter `$key` not found in $filename")
    v = raw[key]
    v isa Real && return Float64(v)
    if v isa AbstractString
        parsed = tryparse(Float64, strip(v))
        parsed === nothing && error(
            "athinput parameter `$key` = \"$v\" in $filename is not a valid float literal. " *
            "Athena++ silently truncates malformed numbers (e.g. `1.0e-3.5` → 1.0e-3), so this " *
            "run may have used the wrong value — fix the athinput (use e.g. `3.1623e-4` for 10^-3.5).")
        return parsed
    end
    error("athinput parameter `$key` = $v (::$(typeof(v))) in $filename is not numeric.")
end

# Cooling is n_e n_H Lambda(T), with n_tot = rho/(MU*AMU).
# The fixed composition gives n_e n_H = MU^2/(MU_E*MU_H) * n_tot^2.
const NE_NH_PER_NTOT2 = MU^2 / (MU_E * MU_H)   # ≈ 0.2267  (n_e n_H / n_tot²; reciprocal ≈ 4.41)

"""
    cooling_rate_cgs(n_tot_cgs, Lambda) -> erg cm⁻³ s⁻¹

Volumetric radiative cooling rate ``ε = n_e n_H Λ`` matching the Athena++ Townsend solver
(`src/cooling/cooling.hpp`). `n_tot_cgs` is the TOTAL number density; for the fixed
fully-ionized composition `n_e n_H = `[`NE_NH_PER_NTOT2`](@ref)`· n_tot²` (≈ 4.41× smaller
than `n_tot² Λ`). Single source of truth for the cooling rate; broadcast over arrays as
`cooling_rate_cgs.(n_cgs, Lambda)`.
"""
@inline cooling_rate_cgs(n_tot_cgs, Lambda) = NE_NH_PER_NTOT2 * n_tot_cgs^2 * Lambda

"""
    cooling_time_cgs(n_tot_cgs, T_cgs, Lambda; gamma = 5/3) -> s

Radiative cooling time ``t_cool = n_tot k_B T / [(γ−1) n_e n_H Λ]``: thermal-energy density
of an ideal gas over the cooling rate [`cooling_rate_cgs`](@ref). The default γ = 5/3 gives
the monatomic ``(3/2) n_tot k_B T / (n_e n_H Λ)``. Pass `gamma = params.gamma` to follow a
run's actual adiabatic index. Single source of truth for the cooling time; broadcast as
`cooling_time_cgs.(n_cgs, T_cgs, Lambda)`.
"""
@inline cooling_time_cgs(n_tot_cgs, T_cgs, Lambda; gamma = 5.0 / 3.0) =
    n_tot_cgs * KB * T_cgs / ((gamma - 1.0) * cooling_rate_cgs(n_tot_cgs, Lambda))

# Unit conversion factors
const CM_PER_PC  = 3.086e18     # cm per parsec
const CM_PER_KPC = 3.086e21     # cm per kiloparsec
const SEC_PER_MYR = 3.156e13    # seconds per Myr
const KM_PER_CM  = 1.0e-5       # km per cm

"""
    CodeUnits

A struct containing the unit system for Athena++ simulations.

# Default units:
- Length: 1 kpc = 3.086×10²¹ cm
- Temperature: 10⁶ K
- Number density: 1 cm⁻³

# Derived units:
- Density: ρ = n × amu × μ
- Pressure: P = kB × n × T
- Velocity: v = √(P/ρ)
- Time: t = L/v
"""
struct CodeUnits
    # Base units
    length_cgs::Float64      # [cm]
    temp_cgs::Float64        # [K]
    n_cgs::Float64           # [cm⁻³]
    
    # Derived units
    rho_cgs::Float64         # [g/cm³]
    pres_cgs::Float64        # [erg/cm³] = [dyne/cm²]
    vel_cgs::Float64         # [cm/s]
    time_cgs::Float64        # [s]
    
    # Convenient conversions
    length_pc::Float64       # [pc]
    length_kpc::Float64      # [kpc]
    vel_kms::Float64         # [km/s]
    time_myr::Float64        # [Myr]
    
    function CodeUnits(; 
            unit_len::Float64  = 3.086e21,      # 1 kpc in cm
            unit_temp::Float64 = 1.0e6,         # 10⁶ K
            unit_n::Float64    = 1.0            # 1 cm⁻³
        )
        # Derived units (matching the Athena++ problem generator) [K]
        unit_rho  = unit_n * AMU * MU
        unit_pres = KB * unit_n * unit_temp
        unit_vel  = sqrt(unit_pres / unit_rho)  # Characteristic velocity for normalization
        unit_time = unit_len / unit_vel
        
        # Convenient conversions
        length_pc  = unit_len / CM_PER_PC       # [pc]
        length_kpc = unit_len / CM_PER_KPC      # [kpc]
        vel_kms    = unit_vel * KM_PER_CM       # [km/s]
        time_myr   = unit_time / SEC_PER_MYR    # [Myr]
        
        new(unit_len, unit_temp, unit_n,
            unit_rho, unit_pres, unit_vel, unit_time,
            length_pc, length_kpc, vel_kms, time_myr)
    end
end

"""
    print_units(io::IO, units::CodeUnits)
    print_units(units::CodeUnits)

Print the code unit system in a format similar to Athena++ output.
"""
print_units(units::CodeUnits) = print_units(stdout, units)

function print_units(io::IO, units::CodeUnits)
    println(io, "=" ^ 55)
    println(io, "Units")
    println(io, "=" ^ 55)
    println(io, "Unit Length         : ", round(units.length_pc, sigdigits=6), " pc")
    println(io, "Unit Temperature    : ", units.temp_cgs, " K")
    println(io, "Unit Number Density : ", units.n_cgs, " cm⁻³")
    println(io, "Unit Velocity       : ", round(units.vel_kms, sigdigits=6), " km/s")
    println(io, "Unit Time           : ", round(units.time_myr, sigdigits=6), " Myr")
    println(io)
end

# Simulation Parameters

"""
    SimulationParameters

A struct containing all simulation parameters from an Athena++ input file,
including both raw input parameters, derived physical quantities, and unit conversions.

# Fields
- `raw::Dict{String,Any}`: Raw parameters parsed from the athinput file
- `units::CodeUnits`: System for unit conversions
- Mesh parameters: `x1min`, `x1max`, etc. (code units)
- Physical parameters in code units: `rho0`, `pgas0`, `beta`, etc.
- Physical parameters in CGS: `rho0_cgs`, `pgas0_cgs`, `temp0_cgs`, etc.
- Dimensionless numbers: `S_Lundquist`, `Rm`, `Re`, `Pm`
"""
struct SimulationParameters
    # Raw dictionary for accessing any parameter
    raw::Dict{String,Any}
    
    # Unit system
    units::CodeUnits
    
    # Mesh parameters (code units)
    x1min::Float64
    x1max::Float64
    x2min::Float64
    x2max::Float64
    x3min::Float64
    x3max::Float64
    nx1::Int64
    nx2::Int64
    nx3::Int64
    
    # Domain sizes (code units)
    Lx1::Float64
    Lx2::Float64
    Lx3::Float64
    
    # Grid spacing (code units)
    dx1::Float64
    dx2::Float64
    dx3::Float64
    
    # Physical parameters (code units)
    gamma::Float64
    rho0::Float64
    pgas0::Float64
    T0::Float64
    beta::Float64
    
    # Physical parameters (CGS)
    rho0_cgs::Float64       # [g/cm³]
    n0_cgs::Float64         # [cm⁻³]
    pgas0_cgs::Float64      # [erg/cm³]
    temp0_cgs::Float64      # [K]
    
    # Diffusion coefficients (code units)
    kappa_iso::Float64      # Thermal conductivity
    nu_iso::Float64         # Viscosity
    eta_ohm::Float64        # Resistivity
    
    # Derived MHD quantities (code units)
    cs0::Float64            # Sound speed
    vA0::Float64            # Alfvén speed
    B0::Float64             # Magnetic field strength
    pmag0::Float64          # Magnetic pressure
    
    # Dimensionless numbers
    S_Lundquist::Float64    # Lundquist number
    Rm::Float64             # Magnetic Reynolds number
    Re::Float64             # Reynolds number
    Pm::Float64             # Magnetic Prandtl number
    
    # Resolution diagnostics
    l_eta::Float64          # Resistive scale (code units)
    dx_over_l_eta::Float64  # Resolution check ratio
    
    # Timescales (code units)
    t_sound::Float64        # Sound crossing time
    t_alfven::Float64       # Alfvén crossing time
    
    function SimulationParameters(filename::String; verbose::Bool=false,
                                  unit_len::Float64=3.086e21,
                                  unit_temp::Float64=1.0e6,
                                  unit_n::Float64=1.0)
        # Initialize unit system
        units = CodeUnits(unit_len=unit_len, unit_temp=unit_temp, unit_n=unit_n)
        
        # Read raw parameters from athinput file
        raw = read_athinput(filename)
        
        # Extract mesh parameters
        x1min = Float64(raw["x1min"])
        x1max = Float64(raw["x1max"])
        x2min = Float64(raw["x2min"])
        x2max = Float64(raw["x2max"])
        x3min = Float64(raw["x3min"])
        x3max = Float64(raw["x3max"])
        nx1 = Int64(raw["nx1"])
        nx2 = Int64(raw["nx2"])
        nx3 = Int64(raw["nx3"])
        
        # Compute domain sizes (code units)
        Lx1 = x1max - x1min
        Lx2 = x2max - x2min
        Lx3 = x3max - x3min
        
        # Compute grid spacing (code units)
        dx1 = Lx1 / nx1
        dx2 = Lx2 / nx2
        dx3 = Lx3 / nx3
        
        # Extract physical parameters (code units)
        gamma = Float64(raw["gamma"])              # Adiabatic index
        rho0 = Float64(raw["rho0"])                # Initial mass density [code]
        pgas0 = Float64(raw["pgas0"])              # Initial gas pressure [code]
        T0 = pgas0 / rho0                          # Initial temperature [code]
        beta = Float64(raw["beta"])                # Initial plasma beta
        
        # Convert to CGS units
        n0_cgs = rho0 * units.n_cgs                # Initial number denstiy [cgs]
        rho0_cgs = n0_cgs * AMU * MU               # Initial mass density [cgs]
        pgas0_cgs = pgas0 * units.pres_cgs         # Initial gas pressure [cgs]
        # Temperature: T = (P/ρ) * (μ * amu / kB) = unit_temp * T0
        temp0_cgs = units.temp_cgs * T0            # Initial temperature [cgs]
        
        # Extract diffusion coefficients (code units). Floor viscosity and resistivity to
        # IDEAL_DIFFUSIVITY so explicit-0 "ideal" runs don't divide by zero in the Lundquist /
        # Reynolds / Prandtl numbers below. κ is never divided anywhere, so it is kept as read.
        kappa_iso = require_float(raw, "kappa_iso", filename)
        nu_iso  = max(require_float(raw, "nu_iso",  filename), IDEAL_DIFFUSIVITY)
        eta_ohm = max(require_float(raw, "eta_ohm", filename), IDEAL_DIFFUSIVITY)
        
        # Compute derived MHD quantities (code units)
        # Sound speed: c_s = sqrt(γ * P / ρ)
        cs0 = sqrt(gamma * pgas0 / rho0)
        
        # Mean magnetic pressure: P_mag = P_gas / β
        pmag0 = pgas0 / beta
        
        # Mean magnetic field strength: B = sqrt(2 * P_mag) (code units, μ₀ = 1)
        B0 = sqrt(2.0 * pmag0)
        
        # Alfvén speed: v_A = B / sqrt(ρ)
        vA0 = B0 / sqrt(rho0)
        
        # Compute dimensionless numbers
        # Note: The following estimates are nominal values using global domain size. This is not a bad
        # approximation because the largest driving mode n_low = 1 exactly corresponds to the box size.
        # The Reynolds numbers are calculated using the sound speed as a proxy for the characteristic
        # velocity, and therefore only applies if the turbulence is transonic.

        # Lundquist number: S = v_A * L / η
        S_Lundquist = vA0 * Lx1 / eta_ohm  # Nominal Lundquist number using global domain size
        
        # Magnetic Reynolds number: Rm = c_s * L / η
        Rm = cs0 * Lx1 / eta_ohm  # Nominal magnetic Reynolds number using global domain size and sound speed
        
        # Reynolds number: Re = c_s * L / ν
        Re = cs0 * Lx1 / nu_iso  # Nominal acoustic Reynolds number using global domain size and sound speed
        
        # Magnetic Prandtl number: Pm = ν / η
        Pm = nu_iso / eta_ohm
        
        # Compute resolution diagnostics
        # Resistive scale: l_η ~ L * S^(-3/4)
        l_eta = Lx1 * S_Lundquist^(-3/4)
        # Resolution check: dx / l_η (should be ≤ 1)
        dx_over_l_eta = dx1 / l_eta
        
        # Compute timescales
        # Sound crossing time: t_sound = L / c_s
        t_sound = Lx1 / cs0
        # Alfvén crossing time: t_A = L / v_A
        t_alfven = Lx1 / vA0
        
        # Create the struct instance
        params = new(raw, units,
                     x1min, x1max, x2min, x2max, x3min, x3max, nx1, nx2, nx3,
                     Lx1, Lx2, Lx3, dx1, dx2, dx3,
                     gamma, rho0, pgas0, T0, beta,
                     rho0_cgs, n0_cgs, pgas0_cgs, temp0_cgs,
                     kappa_iso, nu_iso, eta_ohm,
                     cs0, vA0, B0, pmag0,
                     S_Lundquist, Rm, Re, Pm,
                     l_eta, dx_over_l_eta,
                     t_sound, t_alfven)

        # Print summary if verbose
        if verbose
            print_summary(params)
        end

        return params
    end
end

"""
    print_summary(params::SimulationParameters)
    print_summary(io::IO, params::SimulationParameters)

Print a formatted summary of the simulation parameters to `io` (defaults to `stdout`).
"""
print_summary(params::SimulationParameters; kwargs...) = print_summary(stdout, params; kwargs...)

function print_summary(io::IO, p::SimulationParameters; cool_table=nothing)
    units = p.units

    println(io, "=" ^ 70)
    println(io, "Simulation Parameters Summary")
    println(io, "=" ^ 70)
    
    # Job info
    println(io, "\n---------- Job ----------")
    println(io, "Problem ID:        ", p.raw["problem_id"])
    println(io, "Athdf Output Step: ", p.raw["athdf_dt"], " [code] = ", round(p.raw["athdf_dt"] * units.time_myr, sigdigits=4), " Myr")
    
    # Print units
    println(io)
    print_units(io, units)
    
    # Initial conditions
    println(io, "=" ^ 55)
    println(io, "Initial Conditions")
    println(io, "=" ^ 55)
    println(io, "Number Density : ", round(p.n0_cgs, sigdigits=4), " cm⁻³")
    println(io, "Temperature    : ", round(p.temp0_cgs, sigdigits=4), " K")
    println(io)
    
    # Domain info
    println(io, "=" ^ 55)
    println(io, "Domain (code units → physical)")
    println(io, "=" ^ 55)
    println(io, "  x1: [", p.x1min, ", ", p.x1max, "] → L = ", round(p.Lx1 * units.length_kpc, sigdigits=4), " kpc")
    println(io, "  x2: [", p.x2min, ", ", p.x2max, "] → L = ", round(p.Lx2 * units.length_kpc, sigdigits=4), " kpc")
    println(io, "  x3: [", p.x3min, ", ", p.x3max, "] → L = ", round(p.Lx3 * units.length_kpc, sigdigits=4), " kpc")
    println(io)
    
    println(io, "=" ^ 55)
    println(io, "Grid")
    println(io, "=" ^ 55)
    println(io, "  Cells:   (", p.nx1, ", ", p.nx2, ", ", p.nx3, ")")
    println(io, "  dx:      (", round(p.dx1, sigdigits=4), ", ", 
            round(p.dx2, sigdigits=4), ", ", round(p.dx3, sigdigits=4), ") [code]")
    println(io, "  dx:      (", round(p.dx1 * units.length_pc, sigdigits=4), ", ", 
            round(p.dx2 * units.length_pc, sigdigits=4), ", ", round(p.dx3 * units.length_pc, sigdigits=4), ") [pc]")
    println(io)
    
    # Physical parameters
    println(io, "=" ^ 55)
    println(io, "MHD Parameters")
    println(io, "=" ^ 55)
    println(io, "  γ  (adiabatic index): ", round(p.gamma, sigdigits=6))
    println(io, "  β  (plasma beta):     ", p.beta)
    println(io, "  B₀ (magnetic field):  ", round(p.B0, sigdigits=4), " [code]")
    println(io, "  ρ₀ (gas density):     ", round(p.rho0, sigdigits=4), " [code]")
    println(io, "  P₀ (gas pressure):    ", round(p.pgas0, sigdigits=4), " [code]")
    println(io, "  T₀ (gas temperature): ", round(p.T0, sigdigits=4), " [code]")
    println(io)
    
    # Characteristic speeds
    println(io, "=" ^ 55)
    println(io, "Characteristic Speeds")
    println(io, "=" ^ 55)
    println(io, "  c_s (sound speed):    ", round(p.cs0, sigdigits=4), " [code] = ", 
            round(p.cs0 * units.vel_kms, sigdigits=4), " km/s")
    println(io, "  v_A (Alfvén speed):   ", round(p.vA0, sigdigits=4), " [code] = ", 
            round(p.vA0 * units.vel_kms, sigdigits=4), " km/s")
    println(io)
    
    # Diffusion coefficients
    println(io, "=" ^ 55)
    println(io, "Diffusion Coefficients (code units)")
    println(io, "=" ^ 55)
    println(io, "  κ (thermal conductivity): ", p.kappa_iso)
    println(io, "  ν (viscosity):            ", is_ideal_diffusivity(p.nu_iso)  ? "Ideal (≈0)" : p.nu_iso)
    println(io, "  η (resistivity):          ", is_ideal_diffusivity(p.eta_ohm) ? "Ideal (≈0)" : p.eta_ohm)
    println(io)
    
    # Timescales
    println(io, "=" ^ 55)
    println(io, "Timescales")
    println(io, "=" ^ 55)
    println(io, "  t_sound  (L/c_s):     ", round(p.t_sound, sigdigits=4), " [code] = ",
            round(p.t_sound * units.time_myr, sigdigits=4), " Myr")
    println(io, "  t_Alfvén (L/v_A):     ", round(p.t_alfven, sigdigits=4), " [code] = ",
            round(p.t_alfven * units.time_myr, sigdigits=4), " Myr")
    # Eddy turnover time (uses the measured-v_rms default in eddy_turnover_time)
    t_eddy = eddy_turnover_time(p)
    println(io, "  t_eddy   (L/2·v_rms): ", round(t_eddy, sigdigits=4), " [code] = ",
            round(t_eddy * units.time_myr, sigdigits=4), " Myr")
    # Radiative cooling time at (T₀, n₀) and its ratio to t_eddy — printed only when
    # a cooling table is supplied (diagnosis.jl page 1 passes the loaded table).
    if cool_table !== nothing
        t_cool = cooling_time(p, cool_table)
        println(io, "  t_cool   (T₀, n₀):    ", round(t_cool, sigdigits=4), " [code] = ",
                round(t_cool * units.time_myr, sigdigits=4), " Myr")
        println(io, "  t_cool / t_eddy:      ", round(t_cool / t_eddy, sigdigits=4))
    end
    println(io)
    
    # Dimensionless numbers
    println(io, "=" ^ 55)
    println(io, "Dimensionless Numbers")
    println(io, "=" ^ 55)
    println(io, "  S  (Lundquist):         ", format_scientific(p.S_Lundquist))
    println(io, "  Rm (magnetic Reynolds): ", format_scientific(p.Rm))
    println(io, "  Re (kinetic Reynolds):  ", format_scientific(p.Re))
    println(io, "  Pm (magnetic Prandtl):  ", round(p.Pm, sigdigits=4))
    println(io)
    
    # Resolution diagnostics
    println(io, "=" ^ 55)
    println(io, "Resolution Diagnostics")
    println(io, "=" ^ 55)
    println(io, "  l_η (resistive scale):  ", round(p.l_eta, sigdigits=4), " [code] = ", 
            round(p.l_eta * units.length_pc, sigdigits=4), " pc")
    println(io, "  dx / l_η:               ", round(p.dx_over_l_eta, sigdigits=4))
    println(io, "  L / dx (cells/box):     ", p.nx1)
    println(io, "  L / l_η (required):     ", round(p.Lx1 / p.l_eta, sigdigits=4))
    println(io)
    
    # Resolution checks
    println(io, "=" ^ 55)
    println(io, "Resolution Checks")
    println(io, "=" ^ 55)
    if p.dx_over_l_eta <= 1.0
        println(io, "  ✓ Resistive scale RESOLVED (dx/l_η = ", 
                round(p.dx_over_l_eta, sigdigits=3), " ≤ 1)")
    else
        println(io, "  ✗ Resistive scale NOT resolved (dx/l_η = ", 
                round(p.dx_over_l_eta, sigdigits=3), " > 1)")
    end
    
    if p.S_Lundquist >= 5e3
        println(io, "  ✓ Lundquist number sufficient (S = ", 
                format_scientific(p.S_Lundquist), " ≥ 5×10³)")
    else
        println(io, "  ✗ Lundquist number too low (S = ", 
                format_scientific(p.S_Lundquist), " < 5×10³)")
    end
    
    println(io, "\n" * "=" ^ 70)
end

# Utility Functions

"""
    format_scientific(x::Float64)

Format a number in scientific notation for display.
"""
function format_scientific(x::Float64)
    if x == 0.0
        return "0.0"
    end
    exp = floor(Int, log10(abs(x)))
    mantissa = x / 10.0^exp
    return string(round(mantissa, sigdigits=3), "×10", superscript(exp))
end

"""
    superscript(n::Int)

Convert an integer to superscript characters for display.
"""
function superscript(n::Int)
    chars = Dict('0'=>'⁰', '1'=>'¹', '2'=>'²', '3'=>'³', '4'=>'⁴',
                 '5'=>'⁵', '6'=>'⁶', '7'=>'⁷', '8'=>'⁸', '9'=>'⁹', '-'=>'⁻')
    return join([chars[c] for c in string(n)])
end

# Timescale Estimation

"""
    eddy_turnover_time(params::SimulationParameters; v_rms_kms::Float64 = 220.0)

Compute the large-eddy turnover time at the energy-injection (box) scale from
the *measured* saturated rms turbulent speed:

    t_eddy = L_x / (2 · v_rms)

`v_rms` is the saturated 3D rms speed of the volume-filling (warm/hot) phase,
``⟨v_rms⟩_{T > T₀}``, read directly off the simulation.

**Factor of 2 — the energy-containing eddy is half a wavelength.**  The OU
driver injects at wavenumbers ``kL/2π = 1`` and ``2``, so the largest eddies
live at the box scale.  The fundamental mode (``n = 1``) is one full
wavelength ``λ = L_x`` across the box, but a single overturning eddy spans
only *half* a wavelength, so its physical size is ``ℓ ≈ L_x / 2``.  The
turnover time is therefore ``ℓ / v_rms = L_x / (2 · v_rms)``, the standard
driven-turbulence-box convention.

# Arguments
- `v_rms_kms`: Measured saturated rms turbulent speed [km/s] (default: 220.0).

# Returns
- `t_et`:    eddy turnover time in code units
"""
function eddy_turnover_time(params::SimulationParameters; v_rms_kms::Float64 = 220.0)
    v_rms = v_rms_kms / params.units.vel_kms   # measured rms speed: km/s → code units
    t_et  = params.Lx1 / (2 * v_rms)           # ℓ / v_rms with eddy size ℓ = L_x / 2
    return t_et
end

"""
    cooling_time(params::SimulationParameters, cool_table::Dict;
                 T_cgs::Float64 = params.temp0_cgs, n_cgs::Float64 = params.n0_cgs)
    cooling_time(params::SimulationParameters, cool_path::AbstractString; kwargs...)

Reference radiative cooling time at the initial equilibrium state, in **code units**:

    t_cool = e_th / (n_e n_H Λ(T)),   e_th = n_tot k_B T / (γ − 1)
           = n_tot k_B T / [(γ − 1) n_e n_H Λ(T)]

i.e. the per-volume thermal energy of an ideal gas divided by the volumetric radiative
cooling rate n_e n_H Λ — the convention the Athena++ Townsend solver applies (see
`cooling_rate_cgs`), NOT n_tot²Λ. This matches the cell-by-cell definition in `avg_tcool`
(field_deriver.jl) and the normalisation `tcool0` in evolution.jl.

Λ(T) [erg cm³ s⁻¹] is read from the cooling table via `interp_cool_table`.  Only
Λ enters (no heating term), so this is the *radiative* cooling time; the uniform
volume heating that balances cooling at T₀ would make the *net* time diverge.

Pass a `cool_table` Dict (from `read_cool_table`) to reuse an already-loaded table,
or a file path String to read `icm_ppl_cooling.txt` on the spot.

# Arguments
- `T_cgs`: evaluation temperature [K]       (default: initial T₀ = `params.temp0_cgs`).
- `n_cgs`: evaluation number density [cm⁻³] (default: initial n₀ = `params.n0_cgs`).

# Returns
- `t_cool`: cooling time in code units (cgs seconds ÷ `params.units.time_cgs`).
"""
function cooling_time(params::SimulationParameters, cool_table::Dict;
                      T_cgs::Float64 = params.temp0_cgs, n_cgs::Float64 = params.n0_cgs)
    Λ_T        = interp_cool_table(cool_table, T_cgs; column = "Lambda")        # [erg cm³ s⁻¹]
    # Single definition — cooling_time_cgs carries both the n_e n_H rate and the 1/(γ−1).
    t_cool_cgs = cooling_time_cgs(n_cgs, T_cgs, Λ_T; gamma = params.gamma)      # [s]
    return t_cool_cgs / params.units.time_cgs                                   # → code units
end

# Convenience: read the cooling table from a file path, then compute t_cool.
cooling_time(params::SimulationParameters, cool_path::AbstractString; kwargs...) =
    cooling_time(params, read_cool_table(String(cool_path)); kwargs...)

# Pretty Printing

"""
    capture_summary(params::SimulationParameters)

Capture the verbose parameter summary as a string (instead of printing to stdout).
This is the same output produced by `SimulationParameters(...; verbose=true)`,
returned as a `String` for embedding in PDF pages, logs, etc.
"""
function capture_summary(params::SimulationParameters; kwargs...)
    return sprint(io -> print_summary(io, params; kwargs...))
end

"""
    plot_summary_page(summary_text::String; 
                      width=800, fontsize=16, line_spacing=1.15, font=FONT_MONO,
                      pad_top=40, pad_bottom=0, pad_left=40, pad_right=0)

Render the simulation parameter summary text onto a CairoMakie `Figure`
suitable for saving as the first page of a multi-page PDF.

The page height is computed automatically from the number of lines in
`summary_text` so that nothing is cropped.

# Arguments
- `summary_text`: The parameter summary string (from `capture_summary`).
- `width`: Page width in points.
- `fontsize`: Font size for the monospaced text.
- `line_spacing`: Multiplier on `fontsize` for line-to-line distance (default 1.15).
- `font`: Monospace font name.
- `pad_top`, `pad_bottom`, `pad_left`, `pad_right`: Page padding in points.

# Returns
- `fig`: A Makie `Figure` object.
"""
function plot_summary_page(summary_text::String;
                           width=800, fontsize=16, line_spacing=1.15, font=FONT_MONO,
                           pad_top=40, pad_bottom=0, pad_left=40, pad_right=0)
    # Compute page height from the number of text lines
    nlines = count('\n', summary_text) + 1
    text_height = nlines * fontsize * line_spacing
    height = round(Int, text_height + pad_top + pad_bottom)

    fig = Figure(size = (width, height),
                 figure_padding = (pad_left, pad_right, pad_bottom, pad_top))

    # Use a blank Axis that fills the page, with all decorations hidden
    ax = Axis(fig[1, 1],
              xticksvisible = false, yticksvisible = false,
              xticklabelsvisible = false, yticklabelsvisible = false,
              xlabelvisible = false, ylabelvisible = false,
              leftspinevisible = false, rightspinevisible = false,
              topspinevisible = false, bottomspinevisible = false)
    hidedecorations!(ax)
    hidespines!(ax)

    # Render text anchored at top-left of the axis
    text!(ax, 0.0, 1.0;
          text = summary_text,
          font = font,
          fontsize = fontsize,
          align = (:left, :top),
          space = :relative)

    return fig
end

function Base.show(io::IO, params::SimulationParameters, units::CodeUnits)
    print(io, "SimulationParameters(")
    print(io, "nx=$(params.nx1)³, ")
    print(io, "L=$(round(params.Lx1 * units.length_kpc, sigdigits=3)) kpc, ")
    print(io, "T=$(round(params.temp0_cgs/1e6, sigdigits=3))×10⁶ K, ")
    print(io, "β=$(params.beta), ")
    print(io, "S=$(round(params.S_Lundquist, sigdigits=3)))")
end

function Base.show(io::IO, ::MIME"text/plain", params::SimulationParameters, units::CodeUnits)
    println(io, "SimulationParameters:")
    println(io, "  Domain: ", round(params.Lx1 * units.length_kpc, sigdigits=4), " kpc (", 
            params.nx1, "³ cells)")
    println(io, "  T₀ = ", round(params.temp0_cgs/1e6, sigdigits=4), "×10⁶ K, ",
            "n₀ = ", params.n0_cgs, " cm⁻³")
    println(io, "  β = ", params.beta, ", γ = ", round(params.gamma, sigdigits=4))
    println(io, "  S = ", format_scientific(params.S_Lundquist), 
            ", dx/l_η = ", round(params.dx_over_l_eta, sigdigits=3))
    
    # Resolution status
    if params.dx_over_l_eta <= 1.0 && params.S_Lundquist >= 5e3
        print(io, "  Status: ✓ Resolution requirements satisfied")
    else
        print(io, "  Status: ✗ Resolution requirements NOT satisfied")
    end
end

function Base.show(io::IO, units::CodeUnits)
    print(io, "CodeUnits(L=$(round(units.length_pc, sigdigits=4)) pc, ",
          "T=$(units.temp_cgs) K, n=$(units.n_cgs) cm⁻³)")
end