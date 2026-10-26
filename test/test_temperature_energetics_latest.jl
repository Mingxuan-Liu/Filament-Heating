# julia --startup-file=no --project=. test/test_temperature_energetics_latest.jl
# Metadata-only fixtures: no raw simulation fields, reduction, or rendering.
using Test, HDF5
include(joinpath(@__DIR__, "..", "production", "temperature_energetics_latest.jl"))

function latest_test_header(dir, file; saved_time=5.0, root=nothing, levels=nothing)
    path=joinpath(dir,file)
    h5open(path,"w") do f
        saved_time===nothing || (HDF5.attributes(f)["Time"]=saved_time)
        root===nothing || (HDF5.attributes(f)["RootGridSize"]=collect(root))
        levels===nothing || (f["Levels"]=levels)
    end
    path
end

# These dispatch-only fixtures exercise the entry point's grid guard without
# loading a real run deck or touching any simulation fields.
struct LatestTestRun
    dir::String
    name::String
end
struct LatestTestParameters end
run_params(::LatestTestRun)=LatestTestParameters()
resolve_job_dir(run::LatestTestRun)=run.dir
eddy_turnover_time(::LatestTestParameters)=1.0
te_latest_snapshot(dir,run::LatestTestRun,eddy)=te_latest_snapshot(dir,run.name,eddy)

@testset "Latest-only temperature energetics safeguards" begin
    @testset "Cache validation requires current code and unchanged recorded inputs" begin
        mktempdir() do dir
            input=joinpath(dir,"input.txt")
            write(input,"synthetic input")
            cache=joinpath(dir,"cache.h5")
            metadata=Dict{String,Any}("schema"=>TE_CACHE_SCHEMA,
                "code_sha256"=>te_code_hash(),
                "sources"=>Dict("snapshot"=>Dict("path"=>input,"sha256"=>te_sha(input))))
            write_cache()=h5open(cache,"w") do f
                te_write_tree(f,Dict("metadata"=>metadata))
            end
            write_cache()
            @test length(metadata["code_sha256"])==64
            @test load_temperature_energetics(cache;validate_sources=true)["metadata"]==metadata
            metadata["code_sha256"]=repeat("0",64)
            write_cache()
            @test_throws r"Stale temperature energetics source hash" load_temperature_energetics(cache)
            metadata["code_sha256"]=te_code_hash()
            write_cache()
            write(input,"changed input")
            @test_throws r"Changed cached input" load_temperature_energetics(cache;validate_sources=true)
            rm(input)
            @test_throws r"Missing cached input" load_temperature_energetics(cache;validate_sources=true)
        end
    end
    @testset "Selection follows saved time and exact run/output" begin
        mktempdir() do dir
            run="fixture_run"
            latest_test_header(dir,run*".out2.00099.athdf";saved_time=3.0)
            latest_test_header(dir,run*".out2.00003.athdf";saved_time=7.0)
            latest_test_header(dir,run*".out2.00017.athdf";saved_time=5.0)
            # Even unreadable unrelated files must not be opened.
            for file in (run*".out1.00100.athdf","other_run.out2.00100.athdf",
                         run*"_extra.out2.00100.athdf",run*".out2.99999.athdf.tmp")
                write(joinpath(dir,file),"not an HDF5 file")
            end
            selected=te_latest_snapshot(dir,run,2.0)
            @test selected.file==run*".out2.00003.athdf"
            @test selected.index==3
            @test selected.t_code==7.0
            @test selected.t_eddy==3.5
            # Ties among earlier snapshots are harmless; latest must be unique.
            latest_test_header(dir,run*".out2.00018.athdf";saved_time=5.0)
            @test te_latest_snapshot(dir,run,2.0)==selected
            latest_test_header(dir,run*".out2.00004.athdf";saved_time=7.0)
            @test_throws r"Ambiguous latest" te_latest_snapshot(dir,run,2.0)
        end
    end
    @testset "Incomplete or invalid eligible headers never fall back" begin
        for badtime in (NaN,Inf,-Inf,-1.0,nothing)
            mktempdir() do dir
                latest_test_header(dir,"fixture.out2.00001.athdf";saved_time=5.0)
                latest_test_header(dir,"fixture.out2.00002.athdf";saved_time=badtime)
                @test_throws Exception te_latest_snapshot(dir,"fixture",1.0)
            end
        end
        mktempdir() do dir
            latest_test_header(dir,"fixture.out2.00001.athdf";saved_time=5.0)
            write(joinpath(dir,"fixture.out2.00002.athdf"),"incomplete snapshot")
            @test_throws Exception te_latest_snapshot(dir,"fixture",1.0)
        end
        for badname in ("fixture.out2.latest.athdf","fixture.out2.junk.out2.00003.athdf")
            mktempdir() do dir
                latest_test_header(dir,badname)
                @test_throws r"Malformed snapshot" te_latest_snapshot(dir,"fixture",1.0)
            end
        end
        mktempdir() do dir
            @test_throws r"No out2 snapshots" te_latest_snapshot(dir,"fixture",1.0)
            for eddy in (0.0,-1.0,NaN,Inf)
                @test_throws r"Invalid eddy time" te_latest_snapshot(dir,"fixture",eddy)
            end
            latest_test_header(dir,"fixture.out2.00001.athdf";saved_time=prevfloat(2.0))
            @test_throws r"before" te_latest_snapshot(dir,"fixture",1.0)
        end
        mktempdir() do dir
            latest_test_header(dir,"fixture.out2.00001.athdf";saved_time=2.0)
            @test te_latest_snapshot(dir,"fixture",1.0).t_eddy==SAT_T_EDDY
        end
    end
    @testset "Effective-grid guard precedes any fields" begin
        for (root,levels,expected) in (((256,256,256),[0],1024),
                                      ((1024,1024,1024),[1],1024),
                                      ((1024,512,1024),[0],1024))
            mktempdir() do dir
                latest_test_header(dir,"fixture.out2.00001.athdf";root,levels)
                run=LatestTestRun(dir,"fixture")
                # The fixture has no MeshBlockSize or fields. An explicit grid
                # failure proves rejection occurred before attempting either.
                @test_throws r"Expected .*found" temperature_energetics_latest(;run,expected_grid=expected,preflight_only=true)
            end
        end
        mktempdir() do dir
            latest_test_header(dir,"fixture.out2.00001.athdf";root=(1024,1024,1024),levels=[0,1])
            @test_throws r"mixed"i temperature_energetics_latest(;run=LatestTestRun(dir,"fixture"),preflight_only=true)
        end
    end
    @testset "Memory scales with resident batch, not whole volume" begin
        ram=192.0e9
        small=te_latest_memory((32,32,32),512,8;total_memory=ram)
        large=te_latest_memory((32,32,32),32768,8;total_memory=ram)
        @test small.resident_batch_cells==large.resident_batch_cells==8*32^3
        @test large.estimated_bytes>small.estimated_bytes
        @test large.estimated_bytes<2small.estimated_bytes
        @test large.budget_bytes==ram/2
        @test large.estimated_bytes<large.budget_bytes
        @test te_latest_memory((32,32,32),2,8;total_memory=ram).resident_batch_cells==2*32^3
        @test_throws r"exceeds" te_latest_memory((32,32,32),32768,32768;total_memory=ram)
        @test_throws r"exceeds" te_latest_memory((32,32,32),512,8;total_memory=2.0^30)
        for (mb,nb,batch) in (((0,32,32),512,8),((-1,32,32),512,8),
                              ((32,32,32),0,8),((32,32,32),512,0))
            @test_throws r"Invalid block layout" te_latest_memory(mb,nb,batch;total_memory=ram)
        end
    end
    @testset "CLI cannot select or average multiple states" begin
        for option in ("--snapshot","--snapshots","--stage","--average","--temporal-average",
                       "--production","--allow-production-run")
            @test_throws r"only the latest single snapshot" temperature_energetics_latest_main([option,"5,7,8,10"])
        end
        for option in ("--run","--expected-grid","--batch-blocks")
            @test_throws r"Missing value" temperature_energetics_latest_main([option])
        end
        for args in (["--expected-grid","0"],["--batch-blocks","0"])
            @test_throws r"must be positive" temperature_energetics_latest_main(args)
        end
    end
    @testset "Changed-input caches are preserved outside reusable paths" begin
        mktempdir() do dir
            cache=joinpath(dir,"00050.h5")
            paths=[cache; [joinpath(dir,"00050_$(b).tsv") for b in ("primary","double","shifted")]]
            for (i,path) in enumerate(paths); write(path,"fixture $i"); end
            other=joinpath(dir,"00049.h5");write(other,"previous snapshot")
            quarantine=te_latest_quarantine(cache)
            @test dirname(quarantine)==dir
            @test all(!ispath(path) for path in paths)
            @test [read(joinpath(quarantine,basename(path)),String) for path in paths]==["fixture $i" for i in 1:4]
            @test read(other,String)=="previous snapshot"
            # Partial outputs are safe too; a second quarantine cannot overwrite
            # the first rejected cache or an unrelated completed state.
            write(cache,"partial output")
            second=te_latest_quarantine(cache)
            @test second!=quarantine
            @test readdir(second)==[basename(cache)]
            @test read(joinpath(second,basename(cache)),String)=="partial output"
            @test read(joinpath(quarantine,basename(cache)),String)=="fixture 1"
        end
    end
end
