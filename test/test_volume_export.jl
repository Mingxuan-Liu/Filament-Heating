using Test, Random
include(joinpath(@__DIR__,"..","visualization","export_volume.jl"))

"""Anisotropic, non-centred, scrambled meshblocks with uniform refinement."""
function volume_fixture(path; mixed=false, duplicate=false, stretched=false)
    nx=[8,12,16]; mb=[4,4,4]; origin=[-2.0,1.0,3.0]; dx=[.25,.5,.75]
    slots=[[x,y,z] for z in 0:3 for y in 0:2 for x in 0:1]
    shuffle!(MersenneTwister(42),slots); duplicate && (slots[1]=slots[2])
    loc=hcat(slots...); raw=zeros(Float32,4,4,4,24,7)
    truth=[zeros(Float32,Tuple(nx)) for _ in 1:7]
    for b in 1:24, k in 1:4,j in 1:4,i in 1:4
        x,y,z=loc[:,b].*mb.+[i,j,k]
        vals=Float32[1+.01x+.02y+.03z,2+.03x,.2+.001x,.3+.002y,.4+.003z,.01x+.005y,.02z+.001y]
        for q in 1:7; raw[i,j,k,b,q]=vals[q];truth[q][x,y,z]=vals[q];end
    end
    h5open(path,"w") do f
        a=HDF5.attributes(f)
        a["RootGridSize"]=nx.÷2; a["MeshBlockSize"]=mb; a["NumMeshBlocks"]=24
        a["DatasetNames"]=["prim","user_out_var"];a["VariableNames"]=VOLUME_INPUTS
        a["NumVariables"]=[5,2];a["Time"]=7.125;a["Coordinates"]="cartesian"
        levels=ones(Int,24); mixed && (levels[1]=0)
        f["Levels"]=levels;f["LogicalLocations"]=loc;f["prim"]=raw[:,:,:,:,1:5]
        f["user_out_var"]=raw[:,:,:,:,6:7]
        for d in 1:3
            faces=[origin[d]+(loc[d,b]*mb[d]+i)*dx[d] for i in 0:4,b in 1:24]
            stretched && d==2 && (faces[2,1]+=.1)
            f["x$(d)f"]=faces
        end
    end
    truth
end

@testset "Bounded volume export" begin
    mktempdir() do tmp
        path=joinpath(tmp,"fixture.athdf4");truth=volume_fixture(path);g=volume_grid(path)
        @test g.nx==[8,12,16]
        @test g.level==1
        @test g.origin==[-2,1,3]
        @test g.spacing==[.25,.5,.75]
        names=VOLUME_INPUTS
        # Cross meshblock boundaries, preserve x1-fastest orientation.
        lo=[2,3,5];hi=[7,10,12]
        region=h5open(f->read_region(f,g,lo,hi),path,"r")
        for (q,name) in enumerate(names)
            @test region[name]==truth[q][3:8,4:11,6:13]
        end
        params=(units=CodeUnits(),)
        table=load_emission_tables(load_emission_config()).halpha
        fields=derive_volume(region,params,table)
        @test fields[1]≈region["rho"].*params.units.n_cgs
        @test fields[2]≈region["press"]./region["rho"].*params.units.temp_cgs
        @test fields[3]≈2 .*region["press"]./(region["Bcc1"].^2 .+region["Bcc2"].^2 .+region["Bcc3"].^2)
        reference=emissivity(region,table,params;column="gamma_total")
        @test fields[4]≈reference rtol=8e-8
        rate=params.units.pres_cgs/params.units.time_cgs
        @test fields[5]≈region["ohmic_heating"].*rate rtol=8e-8
        @test fields[6]≈region["viscous_heating"].*rate rtol=8e-8
        reduced=coarse_piece(fields,[6,8,8],[2,2,2])
        @test size(reduced[1])==(3,4,4)
        for q in 1:6
            @test sum(Float64.(reduced[q]))*8≈sum(Float64.(fields[q])) rtol=1e-7
        end
        @test log_sample(0)==-99
        @test log_sample(Inf)==99
        @test log_sample(1e-25)≈-25
        bad=deepcopy(region);bad["rho"][1]=0
        @test_throws Exception derive_volume(bad,params,table)
        for name in ["ohmic_heating","viscous_heating"], v in [-1f0, Inf32, NaN32]
            bad=deepcopy(region);bad[name][1]=v
            @test_throws Exception derive_volume(bad,params,table)
        end
        zero=deepcopy(region);zero["ohmic_heating"].=0;zero["viscous_heating"].=0
        @test all(==(0),derive_volume(zero,params,table)[5])
        @test all(==(0),derive_volume(zero,params,table)[6])
        for kw in [(:mixed,true),(:duplicate,true),(:stretched,true)]
            broken=joinpath(tmp,string(first(kw))*".athdf")
            volume_fixture(broken;Dict([kw])...)
            @test_throws Exception volume_grid(broken)
        end
        p=Dict("grid"=>[8,12,16],"piece_edge"=>4)
        ps=pieces(p);cover=zeros(Int,8,12,16)
        for s in ps
            rr=Tuple((s.lo[d]+1):(s.hi[d]+1) for d in 1:3);cover[rr...].+=1
        end
        @test all(==(1),cover)
        @test length(ps)==24
        @test all(s->all(s.point_hi.<=p["grid"].-1),ps)
        # A malformed completion marker can never authorize cache reuse.
        @test !valid_piece(tmp,1,Dict("id"=>"fixture"))
        write(joinpath(tmp,"piece_00001.vti"),"complete-vti")
        write(joinpath(tmp,"piece_00001.h5"),"complete-coarse")
        write_toml(joinpath(tmp,"piece_00001.toml"),Dict("id"=>"fixture",
            "vti_sha256"=>file_sha(joinpath(tmp,"piece_00001.vti")),
            "coarse_sha256"=>file_sha(joinpath(tmp,"piece_00001.h5"))))
        @test valid_piece(tmp,1,Dict("id"=>"fixture"))
        # Images/movie exports still validate native checksums without browser files.
        rm(joinpath(tmp,"piece_00001.h5"))
        @test !valid_piece(tmp,1,Dict("id"=>"fixture"))
        @test valid_piece(tmp,1,Dict("id"=>"fixture","export_web"=>false))
        @test !valid_piece(tmp,1,Dict("id"=>"other-snapshot"))
        write(joinpath(tmp,"piece_00001.vti"),"damaged")
        @test !valid_piece(tmp,1,Dict("id"=>"fixture","export_web"=>false))
        @test !valid_piece(tmp,1,Dict("id"=>"fixture"))
        write_toml(joinpath(tmp,"piece_00001.toml"),Dict("id"=>"fixture","vti_sha256"=>"x","coarse_sha256"=>"x"))
        @test !valid_piece(tmp,1,Dict("id"=>"fixture"))
    end
end
