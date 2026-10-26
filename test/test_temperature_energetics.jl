# julia --startup-file=no --project=. test/test_temperature_energetics.jl
# Development fixtures and residual reports belong under test/ and results/.
using Test, Random, TOML, Printf
include(joinpath(@__DIR__, "..", "production", "temperature_energetics_core.jl"))
using .TemperatureEnergetics

const VALIDATION_RECORDS = Dict{String,Any}[]
const SYNTHETIC_RTOL = 256eps(Float64)
function check_close(label, actual, expected; n = 1, rtol = SYNTHETIC_RTOL, atol = 0.0)
    a, e = Float64(actual), Float64(expected)
    delta = abs(a-e)
    relative = e == 0 ? (a == 0 ? 0.0 : Inf) : delta/abs(e)
    passed = isapprox(a, e; rtol, atol)
    push!(VALIDATION_RECORDS, Dict("test" => label, "samples" => n, "actual" => a, "expected" => e,
        "absolute_residual" => delta, "relative_residual" => relative, "rtol" => rtol,
        "atol" => atol, "status" => passed ? "pass" : "fail"))
    @test passed
    actual
end
function check_all_additive(label, actual, expected; n, compare_count = true)
    for region in ("whole", "underflow", "overflow", "window", "zero_cooling"), key in ADDITIVE_KEYS
        key == "count" && !compare_count && continue
        check_close("$label.$region.$key", actual[region][key], expected[region][key]; n)
    end
    for key in ADDITIVE_KEYS
        key == "count" && !compare_count && continue
        for i in eachindex(actual["bins"][key])
            check_close("$label.bins.$key.$i", actual["bins"][key][i], expected["bins"][key][i]; n)
        end
    end
end
# This reference uses extended precision dot products on the raw cell arrays,
# not the production accumulator, histogram indices, or derived calculations.
independent_integral(field, volume) = Float64(sum(BigFloat(field[i])*BigFloat(volume[i]) for i in eachindex(field)))

@testset "Temperature energetics scientific definitions" begin
    @testset "A: heterogeneous cells distinguish estimator meanings" begin
        T = [1e4, 1e4]; v = [1., 2.]; rho = [1., 3.]
        eta = [3., 0.25]; nu = [1., 0.75]; H = [4., 1.]; C = [1., 9.]
        r = reduce_cells(T, rho, v, eta, nu, C, zeros(2); edges = [-3., -1.])
        w, d = r["whole"], r["derived"]
        for (key, expected) in (("V",3.),("M",7.),("Q_tot",6.),("L",19.),("Q_eta",3.5),("Q_nu",2.5))
            check_close("A.$key", w[key], expected; n = 2)
        end
        check_close("A.R", d["R_tot"][1], 6/19; n = 2)
        check_close("A.s", d["s_tot"][1], 6/7; n = 2)
        lum_weighted = sum((C .* v) .* (H ./ C)) / sum(C .* v)
        mass_weighted_specific = sum((rho .* v) .* (H ./ rho)) / sum(rho .* v)
        wrong_volume_ratio = sum(v .* (H ./ C)) / sum(v)
        wrong_mass_heating = sum(rho .* v .* H) / sum(rho .* v)
        wrong_volume_specific = sum(v .* (H ./ rho)) / sum(v)
        check_close("A.independent_luminosity_weighted", lum_weighted, 6/19; n = 2)
        check_close("A.independent_mass_specific", mass_weighted_specific, 6/7; n = 2)
        check_close("A.wrong_volume_ratio_reference", wrong_volume_ratio, 38/27; n = 2)
        check_close("A.wrong_mass_heating_reference", wrong_mass_heating, 10/7; n = 2)
        @test !isapprox(d["R_tot"][1], wrong_volume_ratio)
        @test !isapprox(d["s_tot"][1], wrong_mass_heating)
        @test !isapprox(d["s_tot"][1], wrong_volume_specific)
        check_close("A.channel_sum", w["Q_eta"] + w["Q_nu"], w["Q_tot"]; n = 2)
    end

    @testset "B: limiting fields" begin
        v = [0.25, 0.5, 2., 4.]; n = length(v); T = fill(1e4,n)
        r = reduce_cells(T,fill(3.,n),v,fill(2.,n),fill(4.,n),fill(7.,n),fill(0.2,n); edges = [-3., -1.])
        for (k, expectation) in (("V",sum(v)),("M",3sum(v)),("Q_tot",6sum(v)),("L",7sum(v)),("G",0.2sum(v)))
            check_close("B.uniform.$k",r["whole"][k],expectation;n)
        end
        check_close("B.uniform.R",r["derived"]["R_tot"][1],6/7;n)
        check_close("B.uniform.s",r["derived"]["s_tot"][1],2.;n)
        C = [0.1, 3.0, 20.0, 4.0]; rho = [0.2, 4., 0.3, 10.]
        R = 2.75; H = R .* C
        r = reduce_cells(T,rho,v,0.3H,0.7H,C,zeros(n);edges = [-3.,-1.])
        check_close("B.proportional_cooling",r["derived"]["R_tot"][1],R;n)
        s = 4.25; H = s .* rho
        r = reduce_cells(T,rho,v,0.2H,0.8H,C,zeros(n);edges = [-3.,-1.])
        check_close("B.proportional_density",r["derived"]["s_tot"][1],s;n)
    end

    @testset "C: explicit density prefactors at fixed fields" begin
        rho = [0.2, 1., 3., 7.]; v = [1., 0.5, 2., 0.25]; n = length(v)
        T = fill(1e4,n); eta = fill(2.,n); nu = 0.4rho; cooling = 0.7rho.^2
        base = reduce_cells(T,rho,v,eta,nu,cooling,zeros(n);edges = [-3.,-1.])
        factor = 5.0
        changed = reduce_cells(T,factor*rho,v,eta,factor*nu,factor^2*cooling,zeros(n);edges = [-3.,-1.])
        for (key, scale) in (("M",factor),("Q_nu",factor),("Q_eta",1.),("L",factor^2))
            check_close("C.$key",changed["whole"][key],scale*base["whole"][key];n)
        end
        check_close("C.s_nu",changed["derived"]["s_nu"][1],base["derived"]["s_nu"][1];n)
        check_close("C.s_eta",changed["derived"]["s_eta"][1],base["derived"]["s_eta"][1]/factor;n)
    end

    @testset "D: unequal volumes, independent totals and partition invariance" begin
        rng = MersenneTwister(17032026); n = 257
        T = 10.0 .^ (2 .+ 8rand(rng,n)); rho = 10.0 .^ (-3 .+ 5rand(rng,n))
        v = 10.0 .^ (-2 .+ 4rand(rng,n)); eta = 10.0 .^ (-8 .+ 12rand(rng,n))
        nu = 10.0 .^ (-8 .+ 12rand(rng,n)); C = 10.0 .^ (-6 .+ 11rand(rng,n)); g = rand(rng,n)
        # The fixture includes a zero-radiation cell with retained dissipative power.
        C[100] = 0.0
        fields = (T,rho,v,eta,nu,C,g); edges = collect(range(-3.,2.;length=17))
        r = reduce_cells(fields...;edges)
        for (key, field) in (("V",ones(n)),("M",rho),("Q_eta",eta),("Q_nu",nu),("Q_tot",eta.+nu),("L",C),("G",g))
            ref = independent_integral(field,v)
            check_close("D.independent.$key",r["whole"][key],ref;n)
            reconstructed = sum(r["bins"][key])+r["underflow"][key]+r["overflow"][key]
            check_close("D.partition.$key",reconstructed,ref;n)
        end
        @test sum(r["bins"]["count"])+r["underflow"]["count"]+r["overflow"]["count"] == n
        selected = 8000.0 .<= T .<= 30000.0
        @test r["window"]["count"] == count(selected)
        for (key, field) in (("V",ones(n)),("M",rho),("Q_eta",eta),("Q_nu",nu),("Q_tot",eta.+nu),("L",C),("G",g))
            expected = independent_integral(field[selected],v[selected])
            check_close("D.exact_window.$key",r["window"][key],expected;n=count(selected))
        end
        fV = sum(v[selected])/sum(v)
        fM = sum((rho.*v)[selected])/sum(rho.*v)
        for (channel, field) in (("eta",eta),("nu",nu),("tot",eta.+nu))
            fQ = independent_integral(field[selected],v[selected])/independent_integral(field,v)
            check_close("D.fraction.$channel",r["window_fractions"]["f_Q_"*channel],fQ;n)
            check_close("D.mass_enhancement.$channel",r["window_fractions"]["E_M_"*channel],fQ/fM;n)
            check_close("D.volume_enhancement.$channel",r["window_fractions"]["E_V_"*channel],fQ/fV;n)
        end
        perm = randperm(rng,n)
        reordered = reduce_cells((f[perm] for f in fields)...;edges)
        check_all_additive("D.reorder",reordered,r;n)
        splitfields = (repeat(T;inner=2), repeat(rho;inner=2), repeat(v./2;inner=2),
                       repeat(eta;inner=2),repeat(nu;inner=2),repeat(C;inner=2),repeat(g;inner=2))
        split = reduce_cells(splitfields...;edges)
        check_all_additive("D.split",split,r;n=2n,compare_count=false)
        a = init_accumulator(;edges)
        for idx in (1:31,32:99,100:257)
            update_cells!(a,(f[idx] for f in fields)...)
        end
        streamed = finalize_accumulator(a)
        check_all_additive("D.stream",streamed,r;n)
        left, right = init_accumulator(;edges), init_accumulator(;edges)
        update_cells!(left,(f[1:111] for f in fields)...)
        update_cells!(right,(f[112:end] for f in fields)...)
        merged = finalize_accumulator(merge_accumulators!(left,right))
        check_all_additive("D.merge",merged,r;n)
        for name in ("R_tot","s_tot")
            for i in eachindex(r["derived"][name])
                isfinite(r["derived"][name][i]) || continue
                check_close("D.split.$name.$i",split["derived"][name][i],r["derived"][name][i];n)
            end
        end
    end

    @testset "E: logarithmic measure and rebinning" begin
        edges = [-3.,-2.5,-2.,-1.5,-1.]; coarse_edges = edges[1:2:end]
        T = [1200.,2500.,5000.,8000.,12000.,25000.,50000.,95000.]
        n = length(T); rho = [1.,2.,4.,3.,2.,5.,7.,9.]; v = [1.,0.5,2.,3.,0.25,1.,2.,4.]
        eta = [1.,3.,4.,7.,2.,1.,2.,4.]; nu = [2.,1.,6.,9.,5.,3.,4.,5.]
        C = [1.,4.,1.,8.,2.,4.,3.,5.]; bg = fill(0.2,n)
        fine = reduce_cells(T,rho,v,eta,nu,C,bg;edges)
        coarse = reduce_cells(T,rho,v,eta,nu,C,bg;edges=coarse_edges)
        dx = diff(edges)
        for (p,q) in (("P_eta","Q_eta"),("P_nu","Q_nu"),("P_tot","Q_tot"),("P_rad","L"),("P_bg","G"))
            check_close("E.integrate.$p",sum(fine["derived"][p].*dx),sum(fine["bins"][q]);n)
            density_ln = fine["bins"][q] ./ (log(10).*dx)
            for i in eachindex(dx)
                check_close("E.base_conversion.$p.$i",fine["derived"][p][i],log(10)*density_ln[i];n)
            end
        end
        for key in ADDITIVE_KEYS, i in 1:2
            check_close("E.merge.$key.$i",sum(fine["bins"][key][(2i-1):2i]),coarse["bins"][key][i];n)
        end
        for i in 1:2
            selection = (2i-1):2i
            merged_q = sum(fine["bins"]["Q_tot"][selection])
            merged_l = sum(fine["bins"]["L"][selection])
            merged_m = sum(fine["bins"]["M"][selection])
            check_close("E.coarse_ratio.$i",coarse["derived"]["R_tot"][i],merged_q/merged_l;n)
            check_close("E.coarse_specific.$i",coarse["derived"]["s_tot"][i],merged_q/merged_m;n)
            @test !isapprox(coarse["derived"]["R_tot"][i],sum(fine["derived"]["R_tot"][selection])/2)
            @test !isapprox(coarse["derived"]["s_tot"][i],sum(fine["derived"]["s_tot"][selection])/2)
        end
        for prefix in ("P","R","s"), i in eachindex(dx)
            check_close("E.channel_sum.$prefix.$i",fine["derived"][prefix*"_tot"][i],
                fine["derived"][prefix*"_eta"][i]+fine["derived"][prefix*"_nu"][i];n)
        end
        # Changing the bins leaves the exact window invariant even when its
        # endpoints cut bins. Shifted bins retain whole-box normalization.
        shifted = reduce_cells(T,rho,v,eta,nu,C,bg;edges = edges .+ 0.25)
        for key in ADDITIVE_KEYS
            check_close("E.shift_window.$key",shifted["window"][key],fine["window"][key];n)
        end
        for (p,q) in (("p_V","V"),("p_M","M"),("p_Q","Q_tot"))
            check_close("E.normalized_integral.$p",sum(shifted["derived"][p].*diff(shifted["edges"])),
                sum(shifted["bins"][q])/shifted["whole"][q];n)
        end
    end

    @testset "G: zeros, invalid inputs and exact edges" begin
        e = [-3.,-2.,-1.,0.]
        T = [1000.,10000.,100000.,1e6,999.,1e6+1,8000.,30000.,prevfloat(8000.),nextfloat(30000.)]
        n=length(T)
        r=reduce_cells(T,ones(n),ones(n),ones(n),zeros(n),ones(n),zeros(n);edges=e)
        @test r["bins"]["count"] == [3,3,2]
        @test r["underflow"]["count"] == 1
        @test r["overflow"]["count"] == 1
        @test r["window"]["count"] == 3 # 10000, 8000, 30000 exactly
        # Six interior powers of ten avoid ambiguous logarithmic round trips.
        b=reduce_cells([1000.,10000.,100000.,1e6],ones(4),2.,ones(4),ones(4),ones(4),zeros(4);edges=e)
        @test b["bins"]["count"] == [1,1,2]
        @test b["whole"]["V"] == 8
        edge_acc = init_accumulator()
        exact_edges = copy(edge_acc.temperature_edges)
        ne = length(exact_edges)
        update_cells!(edge_acc,exact_edges,ones(ne),1.,ones(ne),ones(ne),ones(ne),ones(ne))
        at_edges = finalize_accumulator(edge_acc)
        @test at_edges["bins"]["count"] == [ones(Int,ne-2);2]
        @test at_edges["underflow"]["count"] == 0
        @test at_edges["overflow"]["count"] == 0
        z=reduce_cells([2000.,20000.,2e5],ones(3),ones(3),[0.,2.,0.],zeros(3),[0.,0.,4.],zeros(3);edges=e)
        @test isnan(z["derived"]["R_tot"][1])
        @test z["derived"]["R_tot"][2] == Inf
        @test z["derived"]["R_tot"][3] == 0.0
        @test z["derived"]["s_tot"] == [0.,2.,0.]
        @test z["zero_cooling"]["count"] == 2
        @test z["zero_cooling"]["Q_tot"] == 2
        @test z["zero_cooling"]["L"] == 0
        empty=reduce_cells(Float64[],Float64[],1.,Float64[],Float64[],Float64[],Float64[];edges=e)
        @test empty["whole"]["count"] == 0
        @test all(iszero,empty["bins"]["Q_tot"])
        @test all(isnan,empty["derived"]["s_tot"])
        @test all(isnan,empty["derived"]["R_tot"])
        @test all(iszero,empty["derived"]["P_tot"])
        # Every input channel gets nonfinite and sign validation, including dV.
        bad_checks=0
        for field in 1:7
            illegal = field <= 3 ? (-1.,0.,NaN,Inf,-Inf) : (-1.,NaN,Inf,-Inf)
            for bad in illegal
                arrays = [fill(field == 1 ? 1e4 : 1.,2) for field in 1:7]
                arrays[field][2] = bad
                acc=init_accumulator(;edges=e)
                @test_throws ArgumentError update_cells!(acc,arrays...)
                @test finalize_accumulator(acc)["whole"]["count"] == 0
                bad_checks+=1
            end
        end
        push!(VALIDATION_RECORDS,Dict("test"=>"G.invalid_inputs_atomic_failure","samples"=>bad_checks,"status"=>"pass"))
        @test_throws DimensionMismatch reduce_cells(ones(2),ones(3),1.,ones(2),ones(2),ones(2),ones(2))
        @test_throws DimensionMismatch reduce_cells(ones(2),ones(2),ones(3),ones(2),ones(2),ones(2),ones(2))
        @test_throws ArgumentError init_accumulator(;edges=[0.,0.])
        @test_throws ArgumentError init_accumulator(;edges=[NaN,1.])
        @test_throws ArgumentError init_accumulator(;T0=0.)
        @test_throws ArgumentError merge_accumulators!(init_accumulator(;edges=e),init_accumulator(;edges=e.+0.1))
        for key in ADDITIVE_KEYS
            check_close("G.partition.$key",sum(r["bins"][key])+r["underflow"][key]+r["overflow"][key],r["whole"][key];n)
        end
    end
end

output = joinpath(@__DIR__, "..", "results", "temperature_energetics", "tests")
mkpath(output)
report=Dict{String,Any}("scope"=>"Synthetic tests A, B, C, D, E, G; not evolution-solver energy closure",
    "tolerance_basis"=>"256*eps(Float64) relative, zero absolute tolerance. Inputs are binary64 and sums use compensation; independent references include 256-bit BigFloat dot products. Fixtures have at most 514 cells, without snapshot serialization or model-evaluator error.",
    "rtol"=>SYNTHETIC_RTOL,"atol"=>0.0,"status"=>"pass","records"=>VALIDATION_RECORDS,
    "external_tests"=>Dict("F"=>"separate source-prescription/unit test", "H"=>"separate real-snapshot comparison"))
open(joinpath(output,"synthetic_validation.toml"),"w") do io
    TOML.print(io,report;sorted=true)
end
numeric_records=filter(r->haskey(r,"relative_residual"),VALIDATION_RECORDS)
@printf("Wrote %d numerical residual records; maximum relative residual %.3e, tolerance %.3e\n",length(numeric_records),maximum(r["relative_residual"] for r in numeric_records),SYNTHETIC_RTOL)
println("Validation report: ",joinpath(output,"synthetic_validation.toml"))
