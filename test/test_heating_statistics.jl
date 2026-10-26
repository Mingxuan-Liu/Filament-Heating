using Test, Statistics
include(joinpath(@__DIR__, "..", "production", "heating_statistics.jl"))

@testset "Cold-only unbinned heating regression" begin
    # Cold power law y = 10^-3*x^0.9; a hot outlier must not enter the fit.
    x = collect(range(-29., -22.; length=81))
    ohm = 10.0 .^ x
    visc = 10.0 .^ (-3 .+ 0.9x)
    rho = ones(83); press = vcat(fill(1e4,81),1e6,1e4)
    o = vcat(ohm,1e-24,0.); v = vcat(visc,1e-20,1e-25)
    s=HeatingAccumulator()
    accumulate_heating!(s,rho,press,o,v,1.,1.)
    f=heating_fit(s)
    @test s.n_cells == 83
    @test s.n_positive == 82
    @test s.n_cold == 81
    @test sum(s.cold) == 81
    @test sum(s.all) == 82
    @test f.slope ≈ 0.9 atol=1e-12
    @test f.intercept ≈ -3 atol=1e-11
    @test f.r2 ≈ 1 atol=1e-12
    @test f.rms_dex < 1e-6
    # Streaming chunk boundaries cannot alter the population, counts, or estimator.
    t=HeatingAccumulator()
    for ii in (1:17,18:39,40:83)
        accumulate_heating!(t,rho[ii],press[ii],o[ii],v[ii],1.,1.)
    end
    @test t.all == s.all
    @test t.cold == s.cold
    @test heating_fit(t) == f
    # Boundary temperatures included, invalid/zero rates excluded from log fit.
    b=HeatingAccumulator()
    accumulate_heating!(b,ones(6),[7999.,8000.,30000.,30001.,1e4,1e4],
                        [1e-24,1e-25,1e-26,1e-27,NaN,-1.],fill(1e-24,6),1.,1.)
    @test b.n_cold == 2
    @test b.n_positive == 4
    # No silently manufactured slope for a degenerate population.
    @test isnan(heating_fit(b).slope)
    # Independent direct regression check with nonzero residuals.
    y=-2 .+ 0.85x .+ 0.2sin.(collect(eachindex(x)))
    u=HeatingAccumulator()
    accumulate_heating!(u,ones(81),fill(2e4,81),ohm,10.0.^y,1.,1.)
    ff=heating_fit(u)
    slope=sum((x.-mean(x)).*(y.-mean(y)))/sum(abs2,x.-mean(x))
    @test ff.slope ≈ slope atol=1e-12
    @test ff.r2 ≈ cor(x,y)^2 atol=1e-12
    # Fits retain off-histogram cold cells; the contour code refuses lost probability.
    z=HeatingAccumulator()
    accumulate_heating!(z,ones(3),fill(1e4,3),[1e-40,1e-25,1e-24],[1e-39,1e-24,1e-23],1.,1.)
    @test z.n_cold == 3 && z.clipped_cold == 1
    @test heating_fit(z).slope ≈ 1 atol=1e-12
    @test_throws ErrorException cold_contour_levels(z.cold;total=z.n_cold)
end

@testset "Unbinned cold-core fit from cached bin moments" begin
    # Multiple dense bins with genuine within-bin spread, plus sparse tails.
    x = vcat([-25.02 + .006sin(k) for k in 1:300],
             [-24.90 + .006sin(k) for k in 1:220],
             [-24.77 + .006sin(k) for k in 1:150],
             collect(range(-28.,-22.;length=30)))
    y = vcat([-24.04 + .005cos(k) for k in 1:300],
             [-23.98 + .005cos(k) for k in 1:220],
             [-23.91 + .005cos(k) for k in 1:150],
             collect(range(-22.,-28.;length=30)))
    s=HeatingAccumulator()
    accumulate_heating!(s,ones(length(x)),fill(1e4,length(x)),10.0.^x,10.0.^y,1.,1.)
    level=first(cold_contour_levels(s.cold).levels)
    core=heating_core_fit(s.cold,s.bins;threshold=level)
    bin(z)=clamp(floor(Int,(z-HEATING_LOG_RANGE[1])*HEATING_NBINS/(HEATING_LOG_RANGE[2]-HEATING_LOG_RANGE[1]))+1,1,HEATING_NBINS)
    keep=[s.cold[bin(xx),bin(yy)] >= level for (xx,yy) in zip(x,y)]
    xx,yy=x[keep],y[keep]
    m=sum((xx.-mean(xx)).*(yy.-mean(yy)))/sum(abs2,xx.-mean(xx))
    b=mean(yy)-m*mean(xx)
    @test core.n == count(keep)
    @test core.n < length(x)
    @test core.slope ≈ m atol=1e-10
    @test core.intercept ≈ b atol=1e-9
    @test core.r2 ≈ cor(xx,yy)^2 atol=1e-10
    @test core.rms_dex ≈ sqrt(mean(abs2,yy.-(b.+m.*xx))) atol=1e-10
    @test core.xmin ≈ minimum(xx) atol=1e-12
    @test core.xmax ≈ maximum(xx) atol=1e-12
    # Including every occupied bin recovers the original full-cold unbinned fit.
    merged=heating_core_fit(s.cold,s.bins;threshold=1)
    direct=heating_fit(s)
    @test merged.n == direct.n
    @test merged.slope ≈ direct.slope atol=1e-11
    @test merged.r2 ≈ direct.r2 atol=1e-11
    @test merged.rms_dex ≈ direct.rms_dex atol=1e-11
    @test isnan(heating_core_fit(s.cold,s.bins;threshold=maximum(s.cold)+1).slope)
end

@testset "Enclosed cold-cell probability contours" begin
    h=[10 6;3 1]
    c=cold_contour_levels(h;probabilities=(.5,.8,.95))
    @test c.levels == [10.,6.,3.]
    @test c.enclosed ≈ [.5,.8,.95]
    tied=cold_contour_levels([5 5;0 0];probabilities=(.5,.8,.95))
    @test tied.enclosed == ones(3)
    @test_throws ErrorException cold_contour_levels(zeros(3,3))
end
