# Appendix A at the selected resolution-sequence snapshots. Read native Fourier
# shells only. The independent magnetic cache never replaces a snapshot cache.
if !@isdefined(spectra_series)
    include(joinpath(@__DIR__, "magnetic_spectra.jl"))
end

const SPECTRUM_512_RUN = "512_eta2e-3"

function single_spectrum_target(run::AbstractString)
    run == "128_eta1.3e-2" && return (index=10, t_code=10.0, t_eddy=4.73902264437768,
                                     nx=128, eta=1.3e-2)
    run == "256_eta5e-3" && return (index=10, t_code=10.0, t_eddy=4.73902264437768,
                                   nx=256, eta=5e-3)
    # The same 512³ run and snapshot used in the Appendix A resistivity scan.
    run == SPECTRUM_512_RUN && return (index=10, t_code=10.0, t_eddy=4.73902264437768,
                                      nx=512, eta=2e-3)
    run == "1024_eta8e-4" && return (index=50, t_code=5.0, t_eddy=2.3695113221888398,
                                    nx=1024, eta=8e-4)
    run == "2048_eta3e-4" && return (index=56, t_code=5.260000228881836, t_eddy=2.49272601941028,
                                    nx=2048, eta=3e-4)
    throw(ArgumentError("No high-resolution magnetic spectrum selected for $run"))
end

"""Read just the native shells and verify the selected physical state and spatial grid."""
function single_spectrum_data(run, index; native_cache=nothing)
    target = single_spectrum_target(run)
    index == target.index || throw(ArgumentError("Expected snapshot $(target.index) for $run"))
    path = isnothing(native_cache) ? snap_cache_path(run, index) : native_cache
    isfile(path) || error("Missing magnetic spectrum input: $path")
    # A traditional snap file keeps its box and resolution in the separate run
    # file. A standalone magnetic reduction carries those attributes itself.
    grid_path = isnothing(native_cache) ? run_cache_path(run) : path
    L = h5open(grid_path, "r") do grid
        read_attribute(grid, "run") == run || error("Mismatched run in $grid_path")
        read_attribute(grid, "schema_version") == 1 || error("Unsupported cache version in $grid_path")
        read_attribute(grid, "nx1") == target.nx || error("Mismatched resolution in $grid_path")
        for key in ("nx2", "nx3")
            if haskey(attrs(grid), key)
                read_attribute(grid, key) == target.nx || error("Non-cubic spectrum grid in $grid_path")
            end
        end
        read_attribute(grid, "eta_ohm") ≈ target.eta || error("Mismatched resistivity in $grid_path")
        length_code = Float64(read_attribute(grid, "Lx1"))
        length_code ≈ 8.0 || error("Unexpected box length in $grid_path")
        length_code
    end
    # The FFT extends to the Fourier cube corner, beyond the axis Nyquist.
    fundamental = 2π / L
    edges = turbulence_shell_edges(fundamental, fundamental * sqrt(3.0) * (target.nx ÷ 2))
    density = h5open(path, "r") do snapshot
        read_attribute(snapshot, "run") == run && read_attribute(snapshot, "index") == index ||
            error("Mismatched spectrum snapshot in $path")
        read_attribute(snapshot, "schema_version") == 1 || error("Unsupported cache version in $path")
        read_attribute(snapshot, "t_code") == target.t_code &&
            isapprox(read_attribute(snapshot, "t_eddy"), target.t_eddy; rtol=1e-7) ||
            error("Mismatched saved time in $path")
        haskey(snapshot, "spectra") || error("No native magnetic spectrum in $path. Supply the separate magnetic cache.")
        group = snapshot["spectra"]
        # Skip any legacy spline and read the physical shell measurements.
        fields = (:kn, :Mk, :k_edges, :magnetic_shell_energy)
        data = (; (key => read(group, string(key)) for key in fields if haskey(group, string(key)))...)
        if !isnothing(native_cache) && !(hasproperty(data, :magnetic_shell_energy) && hasproperty(data, :k_edges))
            error("The dedicated magnetic cache must contain explicit shell energies and edges: $path")
        end
        if hasproperty(data, :k_edges)
            length(data.k_edges) == length(edges) && all(isapprox.(data.k_edges, edges; rtol=1e-9)) ||
                error("Incorrect angular shell edges for the native $(target.nx)³ grid in $path")
        end
        compensated_shell_densities(data, L; magnetic_only=true)
    end
    # shell_spectra includes every nonzero Cartesian mode through the corner.
    # This distinguishes a native FFT from a coarsened or half-range spectrum,
    # even if its metadata carries the name of the right simulation.
    centres = sqrt.(edges[1:end-1] .* edges[2:end]) ./ fundamental
    length(density.kn) == length(centres) && all(isapprox.(density.kn, centres; rtol=1e-9)) ||
        error("Native shells in $path do not match the $(target.nx)³ Fourier grid")
    all(>(0), density.Mk) || error("Empty or zero-energy magnetic shell in $path")
    return density
end

function highres_spectrum_series(run, index; native_cache=nothing)
    target = single_spectrum_target(run)
    native = single_spectrum_data(run, index; native_cache)
    kn, Mk = smooth_spectrum(native.kn, native.Mk)
    all(x -> isfinite(x) && x > 0, Mk) || error("Invalid interpolated spectrum for $run")
    return (; run, nx1=target.nx, eta=target.eta, t_eddy=target.t_eddy, kn, Mk,
            m_bounds=extrema(vcat(native.Mk, Mk)))
end
