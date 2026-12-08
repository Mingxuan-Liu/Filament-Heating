# Appendix A at the selected resolution-sequence snapshots. Read native Fourier
# shells only. The independent magnetic cache never replaces a snapshot cache.
if !@isdefined(render_magnetic_spectra)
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

function render_highres_spectra(series, name; fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR,
                                colors=nothing, legend_style=SPECTRA_LEGEND_STYLE, label_snapshot=true)
    # Keep Appendix A's ordinate whenever it contains the entire curve. If a new
    # native high-k tail extends farther, include it with the same log padding.
    lo = minimum(s -> first(s.m_bounds), series)
    hi = maximum(s -> last(s.m_bounds), series)
    ylo, yhi = LIMITS.Mk
    ylims = (lo < ylo ? lo / 1.2 : ylo, hi > yhi ? hi * 1.2 : yhi)
    return render_magnetic_spectra(series, name; kn_limits=HIGH_RES_SPECTRA_KN, mk_limits=ylims,
                                   label_snapshot, fig_dir, preview_dir, colors, legend_style)
end

"""Overlay the sampled 5η_ref sequence. By default 512³ comes from the original Appendix A cache."""
function make_resolution_magnetic_comparison(cache1024::AbstractString, cache2048::AbstractString;
                                             native512=nothing, fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR)
    sources = ((SPECTRUM_512_RUN, native512), ("1024_eta8e-4", cache1024), ("2048_eta3e-4", cache2048))
    series = [highres_spectrum_series(run, single_spectrum_target(run).index; native_cache=path)
              for (run, path) in sources]
    colors = [resolution_style(s.nx1).color for s in series]
    return render_highres_spectra(series, "magnetic_spectra_512_1024_2048"; fig_dir, preview_dir, colors,
                                  legend_style=RESOLUTION_SPECTRA_LEGEND_STYLE)
end

"""Write one high-resolution compensated spectrum with the Appendix A estimator and layout."""
function make_single_magnetic_spectrum(run, index; native_cache=nothing)
    series = highres_spectrum_series(run, index; native_cache)
    return render_highres_spectra([series], "magnetic_spectrum_" * run)
end

"""Overlay the two selected native spectra, each on its own measured shell grid."""
function make_highres_magnetic_comparison(cache1024::AbstractString, cache2048::AbstractString;
                                          fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR)
    sources = (("1024_eta8e-4", cache1024), ("2048_eta3e-4", cache2048))
    series = [highres_spectrum_series(run, single_spectrum_target(run).index; native_cache=path)
              for (run, path) in sources]
    return render_highres_spectra(series, "magnetic_spectra_1024_2048"; fig_dir, preview_dir)
end
