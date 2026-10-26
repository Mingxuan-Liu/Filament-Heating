# julia --startup-file=no --project=. -t 4 test/test_temperature_energetics_parallel.jl
# Pure synthetic cells; no simulation files, caches, or figures are written.
using Test
include(joinpath(@__DIR__, "..", "production", "temperature_energetics_reduce.jl"))
Threads.nthreads()>=4 || error("Run these parallel regression tests with Julia -t 4 or more")

function parallel_fixture()
    mb=(3,5,1);nb=5;shape=(mb...,nb)
    units=(rho_cgs=1e-25,temp_cgs=1.0,pres_cgs=3e-27,time_cgs=2.0,length_cgs=1.5)
    params=(;units,temp0_cgs=1e6)
    edges=collect(range(-3.0,2.0;length=9))
    edges3=(edges,collect(range(-3.0,2.0;length=17)),edges.+5/16)
    thresholds=TemperatureEnergetics.init_accumulator(;edges,T0=params.temp0_cgs).temperature_edges
    temperatures=vcat([100.0,prevfloat(8000.0),8000.0,30000.0,nextfloat(30000.0),1e9],thresholds)
    T=reshape([temperatures[mod1(i,length(temperatures))] for i in 1:prod(shape)],shape)
    rawrho=reshape([2.0^(mod(i,5)-2) for i in 1:prod(shape)],shape)
    rawpress=T.*rawrho # Powers of two preserve exact threshold temperatures.
    ohm=reshape([i%4==0 ? 0.0 : 0.3+0.1i for i in 1:prod(shape)],shape)
    visc=reshape([i%3==0 ? 0.0 : 0.2+0.05i for i in 1:prod(shape)],shape)
    widths=Tuple([0.5+0.03d+0.1i+0.07b for i in 1:mb[d],b in 1:nb] for d in 1:3)
    V=Array{Float64}(undef,shape)
    for b in 1:nb,k in 1:mb[3],j in 1:mb[2],i in 1:mb[1]
        V[i,j,k,b]=widths[1][i,b]*widths[2][j,b]*widths[3][k,b]*units.length_cgs^3
    end
    table=Dict("T"=>[1e2,1e4,1e6,1e9],"Lambda"=>[1e-28,1e-24,1e-22,1e-23])
    hp=(dedt_heat_cgs=2e-27,tcut_frac=0.5,tcut_width=0.01)
    (;mb,nb,T,V,raw=(rawrho,rawpress,ohm,visc),widths,params,table,hp,edges3)
end

function independent_parallel_reference(f,time_code,start_code)
    u=f.params.units
    rho=f.raw[1].*u.rho_cgs
    O=f.raw[3].*(u.pres_cgs/u.time_cgs)
    N=f.raw[4].*(u.pres_cgs/u.time_cgs)
    # Construct physical cells independently of the worker's indexing and scratch.
    C=[time_code>start_code ? cooling_rate_cgs(rho[i]/(MU*AMU),
        interp_cool_table(f.table["T"],f.table["Lambda"],f.T[i])) : 0.0 for i in eachindex(f.T)]
    G=[time_code>start_code ? f.hp.dedt_heat_cgs*HEATING_APPLIED_FACTOR*
        heating_taper(f.T[i]/f.params.temp0_cgs,f.hp) : 0.0 for i in eachindex(f.T)]
    Dict(k=>TemperatureEnergetics.reduce_cells(f.T,rho,f.V,O,N,C,G;edges=e,T0=f.params.temp0_cgs)
         for (k,e) in zip(("primary","double","shifted"),f.edges3))
end

function parallel_synthetic_result(f,workers;time_code=1.0,start_code=0.0,batch_blocks=2)
    pool=te_worker_pool(f.edges3,f.params.temp0_cgs,prod(f.mb)*min(batch_blocks,f.nb);workers,reserved=0)
    ac=Dict(k=>TemperatureEnergetics.init_accumulator(;edges=e,T0=f.params.temp0_cgs)
            for (k,e) in zip(("primary","double","shifted"),f.edges3))
    for first_block in 1:batch_blocks:f.nb
        last_block=min(first_block+batch_blocks-1,f.nb)
        raw=map(x->view(x,:,:,:,first_block:last_block),f.raw)
        te_compute_batch!(pool,raw,f.widths,f.mb,first_block,f.params,f.table,f.hp,time_code,start_code)
    end
    independent=te_merge_workers!(ac,pool)
    result=Dict(k=>TemperatureEnergetics.finalize_accumulator(a) for (k,a) in ac)
    (;result,pool,independent)
end

function assert_parallel_equivalent(got,expected)
    for key in ("whole","underflow","overflow","window","zero_cooling","bins")
        for quantity in TemperatureEnergetics.ADDITIVE_KEYS
            a=got[key][quantity];b=expected[key][quantity]
            if quantity=="count"
                @test a==b
            else
                @test isapprox(a,b;rtol=5e-13,atol=0)
            end
        end
    end
    for key in keys(expected["derived"])
        a=got["derived"][key];b=expected["derived"][key]
        @test length(a)==length(b)
        @test all(isequal(x,y) || (isfinite(x) && isfinite(y) && isapprox(x,y;rtol=5e-13,atol=0)) for (x,y) in zip(a,b))
    end
end

@testset "Parallel temperature energetics" begin
    f=parallel_fixture();original=map(copy,f.raw)
    @testset "Unequal volumes, offsets, exact edges and uneven chunks" begin
        for time_code in (0.0,1.0)
            reference=independent_parallel_reference(f,time_code,0.0)
            for workers in (1,2,3,4)
                output=parallel_synthetic_result(f,workers;time_code)
                for key in ("primary","double","shifted")
                    assert_parallel_equivalent(output.result[key],reference[key])
                end
                @test sum(w.cell_count for w in output.pool)==length(f.T)
                @test minimum(w.min_temperature for w in output.pool)==minimum(f.T)
                @test maximum(w.max_temperature for w in output.pool)==maximum(f.T)
                for key in TemperatureEnergetics.SUM_KEYS
                    @test isapprox(output.independent[key],reference["primary"]["whole"][key];rtol=5e-13,atol=0)
                end
            end
        end
        @test all(isequal(a,b) for (a,b) in zip(f.raw,original))
    end
    @testset "Same partition is deterministic across task scheduling" begin
        first=parallel_synthetic_result(f,4)
        second=parallel_synthetic_result(f,4)
        @test isequal(first.result,second.result)
        @test isequal(first.independent,second.independent)
        # Distinct chunking can change last-bit sum order, never the estimator.
        other=parallel_synthetic_result(f,4;batch_blocks=3)
        for key in ("primary","double","shifted")
            assert_parallel_equivalent(other.result[key],first.result[key])
        end
    end
    @testset "Partitions cover all cells, including empty tails" begin
        for n in (1,2,3,7,15,30,31),workers in (1,2,3,4)
            ranges=[te_chunk_range(n,w,workers) for w in 1:workers]
            @test vcat(collect.(ranges)...)==collect(1:n)
            @test maximum(length.(ranges))-minimum(length.(ranges))<=1
        end
        tiny=te_worker_pool(f.edges3,f.params.temp0_cgs,2;workers=4,reserved=0)
        @test length(tiny)==2
        @test_throws r"Workers must" te_worker_pool(f.edges3,f.params.temp0_cgs,10;workers=Threads.nthreads()+1,reserved=0)
        @test_throws r"Empty resident batch" te_worker_pool(f.edges3,f.params.temp0_cgs,0;workers=1,reserved=0)
    end
    @testset "Late worker failure propagates before merging" begin
        pool=te_worker_pool(f.edges3,f.params.temp0_cgs,length(f.T);workers=4,reserved=0)
        bad=map(copy,f.raw);bad[4][end]=-1.0
        ac=Dict(k=>TemperatureEnergetics.init_accumulator(;edges=e,T0=f.params.temp0_cgs)
                for (k,e) in zip(("primary","double","shifted"),f.edges3))
        # Production merges only after this call succeeds; @sync must join every
        # worker before throwing. There is no HDF5/cache writer in the helper.
        @test_throws CompositeException te_compute_batch!(pool,bad,f.widths,f.mb,1,f.params,f.table,f.hp,1.0,0.0)
        @test all(all(iszero,a.counts) && all(iszero,a.sums) for a in values(ac))
        @test sum(w.cell_count for w in pool)<length(f.T)
        completed_counts=[w.cell_count for w in pool]
        yield()
        @test [w.cell_count for w in pool]==completed_counts
        @test_throws r"Mismatched raw batch fields" te_compute_batch!(pool,(bad[1],bad[2],bad[3],bad[4][1:end-1]),f.widths,f.mb,1,f.params,f.table,f.hp,1.0,0.0)
        tiny=te_worker_pool(f.edges3,f.params.temp0_cgs,1;workers=1,reserved=0)
        @test_throws r"Batch exceeds" te_compute_batch!(tiny,f.raw,f.widths,f.mb,1,f.params,f.table,f.hp,1.0,0.0)
    end
end
