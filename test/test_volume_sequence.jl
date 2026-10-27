using Test
include(joinpath(@__DIR__,"..","visualization","export_sequence.jl"))
@testset "Chronological snapshot discovery" begin
    mktempdir() do tmp
        files=[joinpath(tmp,n) for n in ["later_name.athdf4","earlier_name.athdf","third.athdf"]]
        for (p,t) in zip(files,[0.0,3.2,1.1]);h5open(f->(HDF5.attributes(f)["Time"]=t),p,"w");end
        records=ordered_snapshots(files)
        @test [r.time for r in records]==[0,1.1,3.2]
        @test [r.path for r in records]==files[[1,3,2]]
        @test_throws ErrorException ordered_snapshots(String[])
        dup=joinpath(tmp,"duplicate.athdf");h5open(f->(HDF5.attributes(f)["Time"]=1.1),dup,"w")
        @test_throws ErrorException ordered_snapshots(vcat(files,[dup]))
        invalid=joinpath(tmp,"bad.athdf");h5open(f->(HDF5.attributes(f)["Time"]=NaN),invalid,"w")
        @test_throws ErrorException ordered_snapshots([invalid])
    end
end

@testset "Latest still respects stream and HDF5 Time" begin
    mktempdir() do tmp
        for (name,t) in [("run.out2.99999.athdf",1.0),("run.out2.00001.athdf4",2.0),("run.out1.00050.athdf",2.0)]
            h5open(f->(HDF5.attributes(f)["Time"]=t),joinpath(tmp,name),"w")
        end
        @test basename(select_volume_snapshot(tmp;stream="out2"))=="run.out2.00001.athdf4"
        @test_throws ErrorException select_volume_snapshot(tmp)
        @test_throws ErrorException select_volume_snapshot(tmp;stream="out9")
        @test_throws ErrorException select_volume_snapshot(tmp;stream="wrong")
    end
end
