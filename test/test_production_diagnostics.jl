# Run: julia --startup-file=no --project=. test/test_production_diagnostics.jl
# Small synthetic inputs only; no simulation snapshots are opened.
using Test
include(joinpath(@__DIR__, "..", "production", "reduce.jl"))

@testset "Phase clipping diagnoses both tails without changing bins" begin
    x = [1., 100., .1, 1000., 10., 10., .1, 0., 10.]
    y = [1., 100., 10., 10., .1, 1000., 1000., 10., 0.]
    h = phase_histogram_2d(x, y, 1., 100., 1., 100.; nx=2, ny=2)
    @test h.H == [1. 0.; 0. 1.]  # Both endpoints remain inside the grid.
    @test h.n_clipped == 5
    @test (h.n_x_low, h.n_x_high, h.n_y_low, h.n_y_high) == (2, 1, 1, 2)
    mask = trues(length(x)); mask[7] = false
    hm = phase_histogram_2d(x, y, 1., 100., 1., 100.; nx=2, ny=2, mask=mask)
    @test hm.H == h.H
    @test hm.n_clipped == 4
    @test (hm.n_x_low, hm.n_x_high, hm.n_y_low, hm.n_y_high) == (1, 1, 1, 1)

    bounds = (T_low=h.n_x_low, T_high=h.n_x_high,
              ratio_low=h.n_y_low, ratio_high=h.n_y_high)
    phase = (T=h.x_centres, ratio=h.y_centres, H_ohm=h.H, H_visc=h.H,
             n_clipped_ohm=h.n_clipped, n_clipped_visc=h.n_clipped,
             clipped_bounds_ohm=bounds, clipped_bounds_visc=bounds)
    mktempdir() do dir
        path = joinpath(dir, "snap00001.h5")
        _write_snapshot(path, "synthetic", (index=1, t_code=1., t_eddy=1.),
                        (T0=1.,), Dict(:phase=>phase), (:phase,))
        @test _cache_complete(path, (:phase,))
        h5open(path, "r") do f
            @test read(f["phase/H_ohm"]) == h.H
            @test attrs(f)["phase_n_clipped_ohm"] == 5
            @test attrs(f)["phase_n_clipped_ohm_T_low"] == 2
            @test attrs(f)["phase_n_clipped_visc_ratio_high"] == 2
        end
        # Old caches without optional diagnostic attributes still qualify.
        legacy = joinpath(dir, "legacy.h5")
        h5open(legacy, "w") do f
            attrs(f)["schema_version"] = CACHE_SCHEMA_VERSION
            create_group(f, "phase")
        end
        @test _cache_complete(legacy, (:phase,))
    end
end

@testset "Progress timing preserves results and failures" begin
    @test _reduction_stage(() -> 42, "synthetic") == 42
    @test_throws ErrorException _reduction_stage(() -> error("stage failed"), "synthetic failure")
end
