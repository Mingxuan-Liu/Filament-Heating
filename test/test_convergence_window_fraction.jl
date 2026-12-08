# julia --startup-file=no --project=. test/test_convergence_window_fraction.jl
using Test, Statistics
include(joinpath(@__DIR__, "..", "production", "dissipation_convergence.jl"))

@testset "Hα fraction of matched time-averaged heating" begin
    # Two equally sampled times with different total powers distinguish the two
    # estimators: the integrated energy fraction is 3/5, not (1 + 1/2)/2.
    total = [2.0, 8.0]
    window = [2.0, 4.0]
    run = (eta = [1e-3], tot = [mean(total)], tot_ha = [mean(window)])
    chi = only(conv_window_fraction(run))
    @test chi ≈ sum(window) / sum(total)
    @test chi ≈ 3 / 5
    @test chi != mean(window ./ total)

    # Each simulation may have a different constant injection normalization.
    source = (eta = [3e-3, 1e-4, 8e-4], tot = [8.0, 2.0, 5.0],
              tot_ha = [6.0, 1.0, 0.0], restarted = [true, false, true])
    normalized = merge(source, (tot = source.tot ./ [500.0, 70.0, 120.0],
                                tot_ha = source.tot_ha ./ [500.0, 70.0, 120.0]))
    @test conv_window_fraction(normalized) ≈ conv_window_fraction(source)
    original = deepcopy(source)
    @test conv_window_fraction(source) == [0.75, 0.5, 0.0]
    @test source == original
    @test collect(zip(source.eta, conv_restarted(source), conv_window_fraction(source))) ==
          [(3e-3, true, 0.75), (1e-4, false, 0.5), (8e-4, true, 0.0)]

    # Physical endpoints, plus representative published points, stay in place.
    @test conv_window_fraction((eta = [1., 2.], tot = [2., 3.], tot_ha = [0., 3.])) == [0., 1.]
    coarse = only(filter(r -> r.N == 128, CONVERGENCE_RUNS))
    fiducial = only(filter(r -> r.N == 1024, CONVERGENCE_RUNS))
    refined = only(filter(r -> r.N == 2048, CONVERGENCE_RUNS))
    @test first(conv_window_fraction(coarse)) ≈ 0.7591973244147158
    @test last(conv_window_fraction(fiducial)) ≈ 0.6836734693877551
    @test only(conv_window_fraction(refined)) ≈ 0.6560751398880895
    @test sum(length(conv_window_fraction(r)) for r in CONVERGENCE_RUNS) == 30
    @test all(all(0 .<= conv_window_fraction(r) .<= 1) for r in CONVERGENCE_RUNS)
end

@testset "Measured five-point sequence near five times the reference diffusivity" begin
    original = deepcopy(CONVERGENCE_RUNS)
    points = conv_window_sequence()
    @test length(points) == 5
    @test [p.N for p in points] == [128, 256, 512, 1024, 2048]
    @test [p.index for p in points] == [10, 8, 7, 3, 1]
    @test [p.eta for p in points] == [1.3e-2, 5e-3, 2e-3, 8e-4, 3e-4]
    @test [p.restarted for p in points] == [false, false, false, false, true]
    @test [p.chi for p in points] ≈ [0.7166928988056662, 0.696258469999018, 0.6761693080788559,
                                    0.6836734693877551, 0.6560751398880895]
    @test [p.eta_target for p in points] ≈ [0.005 * 2^(4/3), 0.005, 0.0019842513149602494,
                                           0.0007874506561842958, 0.0003125]
    @test all(abs(log10(p.eta / p.eta_target)) <= 0.03 for p in points)
    @test CONVERGENCE_RUNS == original
    @test conv_window_sequence(reverse(CONVERGENCE_RUNS)) == points

    # The 512³ sequence member is an actual interior survey point, not the maximum
    # diffusivity and not a plotted point at the unsimulated reference coefficient.
    r512 = only(filter(r -> r.N == 512, CONVERGENCE_RUNS))
    p512 = only(filter(p -> p.N == 512, points))
    @test p512.eta != maximum(r512.eta)
    @test p512.eta != p512.eta_target
    @test p512.chi == r512.tot_ha[7] / r512.tot[7]
    @test only(filter(p -> p.N == 128, points)).chi == 0.7741 / 1.0801
    @test mean(p.chi for p in points) ≈ 0.6857738572318769

    # A unique measured point is mandatory; do not interpolate across bracketing
    # coefficients, fall back to an endpoint, or silently choose an ambiguous run.
    with512(etas) = [r.N == 512 ?
        (N = 512, eta = etas, tot = ones(length(etas)),
         tot_ha = fill(0.6, length(etas)), restarted = falses(length(etas))) : r
        for r in CONVERGENCE_RUNS]
    @test_throws ErrorException conv_window_sequence(filter(r -> r.N != 512, CONVERGENCE_RUNS))
    @test_throws ErrorException conv_window_sequence(vcat(CONVERGENCE_RUNS, [r512]))
    @test_throws ErrorException conv_window_sequence(with512([1.5e-3, 3e-3]))
    @test_throws ErrorException conv_window_sequence(with512([2e-3, 2.1e-3]))
    @test_throws ErrorException conv_window_sequence(with512([NaN, Inf, 0.0, -1e-3]))

    inside = p512.eta_target * 10.0^0.029
    outside = p512.eta_target * 10.0^0.031
    accepted = only(filter(p -> p.N == 512, conv_window_sequence(with512([inside]))))
    @test accepted.eta == inside
    @test accepted.chi == 0.6
    @test_throws ErrorException conv_window_sequence(with512([outside]))
end

@testset "All measured coefficients at or above sampled five-reference thresholds" begin
    points = conv_window_high_eta()
    @test [(p.N, p.eta) for p in points] ==
          [(128, 0.013), (256, 0.005), (512, 0.002), (512, 0.003),
           (1024, 0.0008), (2048, 0.0003)]
    @test [p.index for p in points] == [10, 8, 7, 8, 3, 1]
    @test points[4].chi == 0.7252 / 1.1028
    @test mean(p.chi for p in points) ≈ 0.6810780209129141
    @test conv_window_high_eta(reverse(CONVERGENCE_RUNS)) == points
    @test all(p in points for p in conv_window_sequence())
    # Rounded 2048³ remains the paper's sampled boundary, rather than being
    # silently dropped by a strict comparison to the analytic 3.125e-4 target.
    @test last(points).eta < last(points).eta_target
    @test last(points).restarted
end

@testset "Invalid heating fractions fail explicitly" begin
    @test_throws DimensionMismatch conv_window_fraction((eta = [1., 2.], tot = [1.], tot_ha = [0.5]))
    @test_throws DimensionMismatch conv_window_fraction((eta = [1.], tot = [1., 2.], tot_ha = [0.5]))
    @test_throws DimensionMismatch conv_window_fraction((eta = [1.], tot = [1.], tot_ha = [0.5, 0.6]))
    @test_throws DimensionMismatch conv_window_fraction((eta = [1.], tot = [1.], tot_ha = [0.5], restarted = Bool[]))
    for total in (0.0, -1.0, Inf, -Inf, NaN)
        @test_throws DomainError conv_window_fraction((eta = [1.], tot = [total], tot_ha = [0.0]))
    end
    for window in (-0.1, 1.1, Inf, -Inf, NaN)
        @test_throws DomainError conv_window_fraction((eta = [1.], tot = [1.0], tot_ha = [window]))
    end
    @test isempty(conv_window_fraction((eta = Float64[], tot = Float64[], tot_ha = Float64[])))
end
