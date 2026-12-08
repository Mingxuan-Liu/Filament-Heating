# julia --startup-file=no --project=. -t 1 test/test_convergence_fraction_statistics.jl
using Test, Statistics
include(joinpath(@__DIR__, "..", "production", "convergence_fraction_statistics.jl"))

@testset "Paired temporal fraction statistics" begin
    tc = collect(0.0:4.0)
    b = [0., 0., 2., 8., 5.]
    a = [0., 0., 2., 4., 1.]
    s = conv_fraction_statistics(tc, tc, b, a)
    @test s.samples == 3
    @test s.window_code == (2., 4.)
    @test s.mean_total == 5.
    @test s.mean_window ≈ 7 / 3
    @test s.chi ≈ 7 / 15
    @test s.mean_instantaneous ≈ (1 + 0.5 + 0.2) / 3
    @test s.chi != s.mean_instantaneous
    @test s.sigma_instantaneous ≈ sqrt(sum((x - 17 / 30)^2 for x in (1., 0.5, 0.2)) / 2)

    normalized = conv_fraction_statistics(tc, tc, b ./ 500, a ./ 500)
    @test normalized.chi ≈ s.chi
    @test normalized.sigma_instantaneous ≈ s.sigma_instantaneous
    @test normalized.mean_instantaneous ≈ s.mean_instantaneous

    # Perfectly correlated numerator and denominator fluctuate strongly, while
    # their fraction has zero scatter. Independent-error propagation would fail.
    proportional = conv_fraction_statistics(tc, tc, b, 0.75 .* b)
    @test proportional.chi ≈ 0.75
    @test proportional.sigma_instantaneous == 0.
    @test std(b[3:5]) > 0

    fresh = conv_fraction_statistics(collect(0.:6.), collect(0.:6.) ./ 2,
                                     ones(7), fill(0.5, 7))
    restart = conv_fraction_statistics(collect(5.:11.), collect(5.:11.) ./ 2,
                                       ones(7), fill(0.5, 7); restarted = true)
    @test fresh.samples == 3
    @test fresh.window_code == (4., 6.)
    @test restart.samples == 5
    @test restart.window_code == (7., 11.)
    @test conv_fraction_statistics(tc, tc, ones(5), zeros(5)).chi == 0.
    @test conv_fraction_statistics(tc, tc, ones(5), ones(5)).chi == 1.

    @test_throws DimensionMismatch conv_fraction_statistics(tc, tc[1:4], b, a)
    @test_throws ArgumentError conv_fraction_statistics(Float64[], Float64[], Float64[], Float64[])
    @test_throws ArgumentError conv_fraction_statistics(reverse(tc), tc, b, a)
    @test_throws ArgumentError conv_fraction_statistics(tc, [0., 1., 2., 2., 4.], b, a)
    @test_throws ArgumentError conv_fraction_statistics(tc, [0., 1., 2., Inf, 4.], b, a)
    @test_throws ArgumentError conv_fraction_statistics([0., 1.], [0., 1.], [1., 1.], [0., 0.])
    for bad in (0., -1., Inf, NaN)
        @test_throws DomainError conv_fraction_statistics(tc, tc, [1., 1., bad, 1., 1.], zeros(5))
    end
    for bad in (-0.1, 1.1, Inf, NaN)
        @test_throws DomainError conv_fraction_statistics(tc, tc, ones(5), [0., 0., bad, 0., 0.])
    end
end

@testset "Distinct histories at the same resolution" begin
    lower = (N = 512, index = 1, eta = 2e-3, restarted = false)
    upper = (N = 512, index = 2, eta = 3e-3, restarted = false)
    @test conv_fraction_run_name(lower) == "512_eta2e-3"
    @test conv_fraction_run_name(upper) == "512_eta3e-3"
    @test_throws ArgumentError conv_fraction_run_name(merge(lower, (eta = 2.5e-3,)))
    @test_throws ArgumentError conv_fraction_run_name(merge(lower, (N = 256,)))

    # Give the two synthetic histories identical means so the provenance check,
    # rather than a coincidental numerical difference, must reject a swapped run.
    run = (N = 512, eta = [2e-3, 3e-3], tot = [5., 5.], tot_ha = [7 / 3, 7 / 3])
    hst = (time = collect(0.:4.), t_eddy = collect(0.:4.),
           ohm_tot = [0., 0., 1., 4., 2.5], visc_tot = [0., 0., 1., 4., 2.5],
           ohm_win = [0., 0., 1., 2., 0.5], visc_win = [0., 0., 1., 2., 0.5])
    function fixture(name, eta)
        attr = Dict{String,Any}("run" => name, "nx1" => 512, "nx2" => 512,
            "nx3" => 512, "eta_ohm" => eta, "nu_iso" => eta,
            "halpha_T_lo_K" => 8000., "halpha_T_hi_K" => 30000.)
        return (run = name, attr = attr, hst = hst)
    end
    lower_cache = fixture("512_eta2e-3", 2e-3)
    upper_cache = fixture("512_eta3e-3", 3e-3)
    validate(point, cache) = cached_conv_fraction_statistics(run, point;
        rc = cache, temperature_window = (8000., 30000.))
    @test validate(lower, lower_cache).chi ≈ 7 / 15
    @test validate(upper, upper_cache).chi ≈ 7 / 15
    @test_throws ArgumentError validate(lower, upper_cache)
    @test_throws ArgumentError validate(upper, lower_cache)
    @test_throws ArgumentError validate(upper,
        fixture("512_eta3e-3", 2e-3))
end

@testset "Cached history identity and frozen-table validation" begin
    run = (N = 1024, eta = [8e-4], tot = [5.], tot_ha = [7 / 3],
           restarted = [false], samples = [3], window_code = [(2., 4.)],
           run_names = ["1024_eta8e-4"])
    point = (N = 1024, index = 1, eta = 8e-4, restarted = false)
    attr = Dict{String,Any}("run" => "1024_eta8e-4", "nx1" => 1024,
        "nx2" => 1024, "nx3" => 1024, "eta_ohm" => 8e-4, "nu_iso" => 8e-4,
        "halpha_T_lo_K" => 8000., "halpha_T_hi_K" => 30000.)
    hst = (time = collect(0.:4.), t_eddy = collect(0.:4.),
           ohm_tot = [0., 0., 1., 4., 2.5], visc_tot = [0., 0., 1., 4., 2.5],
           ohm_win = [0., 0., 1., 2., 0.5], visc_win = [0., 0., 1., 2., 0.5])
    rc = (run = "1024_eta8e-4", attr = attr, hst = hst)
    validate(r = run, p = point, c = rc) = cached_conv_fraction_statistics(r, p;
        rc = c, temperature_window = (8000., 30000.))
    @test validate().chi ≈ 7 / 15
    @test validate(merge(run, (tot = [5.00005],))).mean_total == 5.
    @test_throws ArgumentError validate(merge(run, (tot = [5.00006],)))
    @test_throws ArgumentError validate(merge(run, (tot_ha = [7 / 3 + 0.00006],)))
    @test_throws ArgumentError validate(merge(run, (samples = [4],)))
    @test_throws ArgumentError validate(merge(run, (window_code = [(1., 4.)],)))
    @test_throws ArgumentError validate(run, merge(point, (restarted = true,)))
    @test_throws ArgumentError validate(run, merge(point, (eta = 3e-4,)))
    @test_throws ArgumentError validate(run, point, merge(rc, (run = "1024_noheat_eta8e-4",)))
    for (key, bad) in (("run", "other"), ("nx1", 512), ("eta_ohm", 3e-4), ("nu_iso", 3e-4),
                       ("halpha_T_lo_K", 9000.), ("halpha_T_hi_K", 20000.))
        modified = merge(attr, Dict(key => bad))
        @test_throws ArgumentError validate(run, point, merge(rc, (attr = modified,)))
    end
    modified = copy(attr); delete!(modified, "halpha_T_lo_K")
    @test_throws ArgumentError validate(run, point, merge(rc, (attr = modified,)))
    modified = copy(attr); delete!(modified, "nu_iso")
    @test_throws ArgumentError validate(run, point, merge(rc, (attr = modified,)))
    @test_throws DimensionMismatch validate(run, point,
        merge(rc, (hst = merge(hst, (visc_tot = [1.],)),)))
end
