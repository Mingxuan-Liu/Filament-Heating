# julia --startup-file=no --project=. test/test_spectrum_density.jl
using Test
include(joinpath(@__DIR__, "..", "production", "reduce.jl"))
if !@isdefined(compensated_shell_densities)
    include(joinpath(@__DIR__, "..", "production", "spectrum_density.jl"))
end
if !@isdefined(render_five_resolution_spectra)
    include(joinpath(@__DIR__, "..", "production", "resolution_magnetic_spectra.jl"))
end
@testset "Resolution comparisons preserve every native shell grid" begin
    mktempdir() do dir
        # Five analytic, distinguishable spectra. Nothing here uses a paper output directory.
        estimator = magnetic_estimator_hash()
        for (i, run) in enumerate(RESOLUTION_SPECTRUM_RUNS)
            amplitude = i / 10
            target = single_spectrum_target(run)
            L = 8.0
            edges = turbulence_shell_edges(2π/L, (2π/L) * sqrt(3.0) * (target.nx ÷ 2))
            k = sqrt.(edges[1:end-1] .* edges[2:end])
            kn = k ./ (2π/L)
            Mk = amplitude .* kn .^ 0.05
            energy = Mk .* diff(edges) ./ k .^ (5/3)
            tag = lpad(string(target.index), 5, '0')
            path = joinpath(dir, run * ".h5")
            h5open(path, "w") do f
                for (key, value) in pairs((; run, schema_version=1, index=target.index, t_code=target.t_code,
                                           t_eddy=target.t_eddy, nx1=target.nx, nx2=target.nx, nx3=target.nx,
                                           Lx1=L, eta_ohm=target.eta, nu_iso=target.eta,
                                           source_basename="$run.out2.$tag.athdf", estimator_sha256=estimator,
                                           arrays_sha256=magnetic_arrays_hash(kn, edges, energy),
                                           real_energy=sum(energy), dc_energy=0.0))
                    attrs(f)[String(key)] = value
                end
                g = create_group(f, "spectra")
                g["kn"], g["k_edges"] = kn, edges
                g["magnetic_shell_energy"] = energy
            end
            series = cached_resolution_series(dir, run, estimator)
            @test series.Mk ≈ amplitude .* series.kn .^ 0.05
            @test [first(series.kn), last(series.kn)] ≈ [first(kn), last(kn)]
            @test first(HIGH_RES_SPECTRA_KN) < first(kn) < last(kn) < last(HIGH_RES_SPECTRA_KN)
        end
        a, b, c = [joinpath(dir, run * ".h5") for run in (HIGHRES_RUNS..., SPECTRUM_512_RUN)]
        @test_throws ErrorException make_highres_magnetic_comparison(b, a; fig_dir=dir, preview_dir=dir)
        @test_throws ErrorException make_highres_magnetic_comparison(a, a; fig_dir=dir, preview_dir=dir)
        @test_throws ErrorException make_highres_magnetic_comparison(a, joinpath(dir,"absent"); fig_dir=dir, preview_dir=dir)
        pdf = make_highres_magnetic_comparison(a, b; fig_dir=dir, preview_dir=dir)
        @test pdf == joinpath(dir, "magnetic_spectra_1024_2048.pdf")
        @test open(stream -> read(stream, 5), pdf) == codeunits("%PDF-")
        @test isfile(joinpath(dir, "magnetic_spectra_1024_2048.png"))
        @test_throws ErrorException make_resolution_magnetic_comparison(a, b; native512=a, fig_dir=dir, preview_dir=dir)
        pdf3 = make_resolution_magnetic_comparison(a, b; native512=c, fig_dir=dir, preview_dir=dir)
        @test pdf3 == joinpath(dir, "magnetic_spectra_512_1024_2048.pdf")
        @test open(stream -> read(stream, 5), pdf3) == codeunits("%PDF-")
        @test isfile(joinpath(dir, "magnetic_spectra_512_1024_2048.png"))
        pdf5 = render_five_resolution_spectra(dir; fig_dir=dir, preview_dir=dir)
        @test pdf5 == joinpath(dir, "magnetic_spectra_128_256_512_1024_2048.pdf")
        @test open(stream -> read(stream, 5), pdf5) == codeunits("%PDF-")
        @test isfile(joinpath(dir, "magnetic_spectra_128_256_512_1024_2048.png"))
        low_run = first(RESOLUTION_SPECTRUM_RUNS)
        @test_throws ErrorException cached_resolution_series(dir, low_run, "stale estimator")
        h5open(joinpath(dir, low_run * ".h5"), "r+") do f
            f["spectra/magnetic_shell_energy"][1] = 0.0
        end
        @test_throws ErrorException cached_resolution_series(dir, low_run, estimator)
    end
end

@testset "A power law integrated over logarithmic shells" begin
    L = 8.0
    edges = (2π / L) .* 2.0 .^ (0:5)
    k = sqrt.(edges[1:end-1] .* edges[2:end])
    kn = k .* (L / (2π))
    # Exact shell integral of k^(-5/3), evaluated at both bin boundaries.
    magnetic = (3 / 2) .* (edges[1:end-1] .^ (-2 / 3) .- edges[2:end] .^ (-2 / 3))
    kinetic = 3 .* magnetic
    modern = (; kn, k_edges = edges, magnetic_shell_energy = magnetic,
              kinetic_shell_energy = kinetic)
    legacy = (; kn, Mk = k .^ (5 / 3) .* magnetic, Ek = k .^ (5 / 3) .* kinetic)
    expected = k[1]^(5 / 3) * magnetic[1] / (edges[2] - edges[1])
    for cache in (legacy, modern)
        curve = compensated_shell_densities(cache, L)
        @test curve.kn ≈ kn
        @test curve.Mk ≈ fill(expected, length(k))
        @test curve.Ek ≈ fill(3 * expected, length(k))
        @test sum((curve.Mk ./ k .^ (5 / 3)) .* diff(edges)) ≈ sum(magnetic)
    end

    for magnetic_only_cache in ((; kn, Mk=legacy.Mk), (; kn, k_edges=edges, magnetic_shell_energy=magnetic))
        curve = compensated_shell_densities(magnetic_only_cache, L; magnetic_only=true)
        @test curve.Mk ≈ fill(expected, length(k))
        @test !hasproperty(curve, :Ek)
        @test_throws ArgumentError compensated_shell_densities(magnetic_only_cache, L)
    end
    @test_throws ArgumentError compensated_shell_densities(modern, 0.0)
    @test_throws ArgumentError compensated_shell_densities(
        merge(modern, (k_edges = reverse(edges),)), L)
    # Historical caches store only centers. Unequal log intervals make a
    # single adjacent-center ratio insufficient to recover their boundaries.
    @test_throws ArgumentError compensated_shell_densities(
        merge(legacy, (kn = kn .* [1, 1, 1.2, 1, 1],)), L)
end
