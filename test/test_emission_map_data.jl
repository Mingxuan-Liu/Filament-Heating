using Test
include(joinpath(@__DIR__, "..", "production", "emission_map_data.jl"))
module EmissionMapDisplayTest
include(joinpath(@__DIR__, "..", "production", "appendix_emission_maps.jl"))
end

# Distinct axis lengths and spacings, reversed block order, uniformly refined
# metadata and variables in different HDF5 datasets expose transposition,
# line-element, root-vs-effective-grid, and field-offset mistakes.
function emission_fixture(path; bad=:none)
    root=(2,3,4); nx=2 .* root; mb=(2,3,2); counts=nx .÷ mb
    nb=prod(counts); loc=hcat((collect(Tuple(id) .- 1) for id in reverse(vec(collect(CartesianIndices(counts)))))...)
    lower=(-2., 0.75, -3.); dx=(0.5,0.25,0.75); upper=lower .+ nx .* dx
    units=CodeUnits()
    p=(nx1=root[1],nx2=root[2],nx3=root[3], x1min=lower[1],x2min=lower[2],x3min=lower[3],
       x1max=upper[1],x2max=upper[2],x3max=upper[3], units=units)
    rho=[Float32(0.035 + 0.1i+0.03j+0.02k) for i in 1:nx[1], j in 1:nx[2], k in 1:nx[3]]
    T=[k==3 ? 8000. : 1e5*(1+i+2j+3k) for i in 1:nx[1], j in 1:nx[2], k in 1:nx[3]]
    press=Float32.(rho .* T ./ units.temp_cgs)
    (bad==:neg) && (rho[1]=-1)
    (bad==:neg_mid) && (rho[1,1,4]=-1)
    h5open(path,"w") do f
        a=HDF5.attributes(f); a["RootGridSize"]=collect(root); a["MeshBlockSize"]=collect(mb)
        a["NumMeshBlocks"]=nb; a["Coordinates"]="cartesian"; a["Time"]=5.25
        a["DatasetNames"]=["primitive1","primitive2"]; a["NumVariables"]=[2,1]
        a["VariableNames"]=["foo","press","rho"]
        levels=ones(Int,nb); bad==:mixed && (levels[end]=0); f["Levels"]=levels
        bad==:duplicate && (loc[:,2] = loc[:,1]); f["LogicalLocations"]=loc
        r=zeros(Float32,mb...,nb,1); pr=zeros(Float32,mb...,nb,2)
        for b in 1:nb
            block=ntuple(d -> (loc[d,b]*mb[d]+1):((loc[d,b]+1)*mb[d]), 3)
            r[:,:,:,b,1] .= view(rho,block...)
            pr[:,:,:,b,2] .= view(press,block...)
        end
        f["primitive1"]=pr; f["primitive2"]=r
        for d in 1:3
            faces=Float32[lower[d]+(loc[d,b]*mb[d]+i)*dx[d] for i in 0:mb[d], b in 1:nb]
            bad==:stretched && d==3 && (faces[2,3] += dx[d]/5)
            f["x$(d)f"]=faces
        end
    end
    return (; p,rho,press,dx,lower,nx)
end

@testset "Intrinsic emission slice and angular intensity" begin
    limits = EmissionMapDisplayTest.EMISSION_MAP_STYLE.slice_limits
    @test limits == (1e-28, 1e-25)
    @test EmissionMapDisplayTest.slice_stretch([0, 1e-28, 1e-27, 1e-26, 1e-25, 1e-24], limits) ≈
        [0, 0, 1/3, 2/3, 1, 1]
    cfg=load_emission_config()
    tables=load_emission_tables(cfg)
    @test isnothing(validate_emission_map_tables(cfg,tables))
    for (key,attr,bad) in ((:halpha,"PRESCRIPTION","ionized"),(:xray,"PROVENANCE","approximation"),
                           (:xray,"quantity","Lambda_X, 2.0 - 10.0 keV"))
        wrong=deepcopy(tables); getproperty(wrong,key).meta[attr]=bad
        @test_throws ErrorException validate_emission_map_tables(cfg,wrong)
    end
    for key in (:halpha,:xray)
        wrong=deepcopy(tables); getproperty(wrong,key).T_K[1]=8000.
        @test_throws ErrorException validate_emission_map_tables(cfg,wrong)
    end
    mktempdir() do tmp
        src=joinpath(tmp,"small.athdf")
        (;p,rho,press,dx,lower,nx)=emission_fixture(src)
        maps=native_emission_maps(src,p,tables;batch_blocks=3)
        slice=native_emission_slice(src,p,tables)
        @test slice.slices == maps.slices
        @test (slice.nx,slice.level,slice.slice_index,slice.slice_coordinate_kpc) ==
              (maps.nx,maps.level,maps.slice_index,maps.slice_coordinate_kpc)
        @test !hasproperty(slice,:projections)
        @test maps.nx==nx && maps.level==1
        @test maps.slice_index==4
        @test maps.slice_coordinate_kpc==(lower[3]+3.5dx[3])*p.units.length_kpc
        @test maps.x_kpc==(lower[1] .+ ((1:nx[1]).-0.5).*dx[1]).*p.units.length_kpc
        @test maps.y_kpc==(lower[2] .+ ((1:nx[2]).-0.5).*dx[2]).*p.units.length_kpc
        dl = dx[3]*p.units.length_cgs
        for (n,(channel,tab,column)) in enumerate(((:halpha,tables.halpha,"gamma_total"),(:xray,tables.xray,"Lambda_band")))
            eps_cube = emissivity(rho,press,tab,p;column)
            expected = dropdims(sum(eps_cube; dims=3); dims=3) .* (dl / (4π)) ./ (180*3600/π)^2
            @test maps.slices[channel]==eps_cube[:,:,4]
            @test maps.projections[channel] ≈ expected rtol=2e-15
            @test isapprox(sum(eps_cube)*prod(dx)*p.units.length_cgs^3,maps.luminosities[n];rtol=2e-15)
        end
        for bad in (:mixed,:duplicate,:stretched,:neg)
            file=joinpath(tmp,"bad_$bad.athdf"); f=emission_fixture(file;bad)
            @test_throws ErrorException native_emission_maps(file,f.p,tables)
            if bad == :neg
                # A bad off-plane cell cannot affect a slice or trigger an input read.
                @test native_emission_slice(file,f.p,tables).slices == maps.slices
            else
                @test_throws ErrorException native_emission_slice(file,f.p,tables)
            end
        end
        file=joinpath(tmp,"bad_mid.athdf"); f=emission_fixture(file;bad=:neg_mid)
        @test_throws ErrorException native_emission_slice(file,f.p,tables)
        # Exercise the same on-disk cache writer that consumes the science arrays.
        run = "emission_fixture"; dir = mkpath(joinpath(tmp,run))
        cp(src,joinpath(dir,"$run.out2.00011.athdf"))
        open(joinpath(dir,"athinput.fixture"),"w") do io
            println(io,"<job>\nproblem_id = $run\n<mesh>")
            for key in (:nx1,:nx2,:nx3,:x1min,:x1max,:x2min,:x2max,:x3min,:x3max)
                println(io,key," = ",p[key])
            end
            println(io,"<hydro>\ngamma = 1.6667\n<problem>\nrho0 = 1\npgas0 = 1\nbeta = 50\nkappa_iso = 0\nnu_iso = 0.001\neta_ohm = 0.001")
        end
        out = withenv("RECON_DATA_ROOT"=>tmp) do
            write_emission_map_cache(run,joinpath(tmp,"maps.h5");index=11)
        end
        h5open(out,"r") do f
            @test read(f,"x_kpc")==maps.x_kpc && read(f,"y_kpc")==maps.y_kpc
            @test read_attribute(f,"snapshot_index")==11 && read_attribute(f,"time_code")==5.25
            for key in (:halpha,:xray)
                @test read(f,"slice/$key")==maps.slices[key]
                @test read(f,"projection/$key")==maps.projections[key]
            end
        end
        readcache = EmissionMapDisplayTest.read_appendix_emission_maps
        @test readcache(out).sb == maps.projections
        @test_throws ErrorException readcache(out; config_hash="invalid")
        @test_throws ErrorException readcache(out; config_hash=repeat("0",64))
        transferred = cp(out,joinpath(tmp,"transferred.h5"))
        expected_hash = repeat("1",64)
        h5open(f -> attrs(f)["config_hash"]=expected_hash, transferred,"r+")
        @test_throws ErrorException readcache(transferred)
        @test readcache(transferred; config_hash=expected_hash).slice == maps.slices
        @test_throws ErrorException readcache(transferred; config_hash=repeat("2",64))
        h5open(f -> attrs(f)["halpha_table_sha256"]="stale", transferred,"r+")
        @test_throws ErrorException readcache(transferred; config_hash=expected_hash)
        withenv("RECON_DATA_ROOT"=>tmp) do
            full = (; index=11, expected_time=5.25, reuse=true)
            saved = stat(out)
            @test write_emission_map_cache(run,out; full...) == out
            @test stat(out).mtime == saved.mtime
            for key in ("slice/halpha", "projection/xray")
                damaged = cp(out,joinpath(tmp,"damaged.h5"); force=true)
                h5open(damaged, "r+") do f
                    f[key][1,1] = nextfloat(f[key][1,1])
                end
                @test_throws ErrorException write_emission_map_cache(run,damaged; full...)
            end
            slim = joinpath(tmp, "slice.h5")
            kwargs = (; index=11, slice_only=true, reuse=true)
            @test_throws ErrorException write_emission_map_cache(run,slim; kwargs..., expected_grid=2048)
            @test_throws ErrorException write_emission_map_cache(run,slim; kwargs..., expected_time=nextfloat(5.25))
            @test !ispath(slim)
            @test write_emission_map_cache(run,slim; kwargs..., expected_time=5.25) == slim
            saved = stat(slim)
            @test write_emission_map_cache(run,slim; kwargs...) == slim
            @test stat(slim).mtime == saved.mtime
            @test readcache(slim; slice_only=true).slice == maps.slices
            @test isnothing(readcache(slim; slice_only=true).sb)
            @test_throws ErrorException readcache(slim)
            h5open(slim) do f
                @test read_attribute(f,"schema_version") == 2
                @test read_attribute(f,"product") == "slice" && !haskey(f,"projection")
                @test read(f,"slice/halpha") == maps.slices.halpha
                @test read(f,"slice/xray") == maps.slices.xray
            end
            @test_throws ErrorException write_emission_map_cache(run,out; kwargs...)
            stale = cp(slim,joinpath(tmp,"slice_other.h5"))
            h5open(f -> attrs(f)["snapshot_file"]="other.out2.00011.athdf", stale,"r+")
            @test_throws ErrorException write_emission_map_cache(run,stale;kwargs...)
            h5open(slim, "r+") do f
                f["slice/xray"][1,1] *= 1.001
            end
            @test_throws ErrorException write_emission_map_cache(run,slim;kwargs...)
        end
        for (key,value) in (("redshift",0.2),("array_axes_julia","x2,x1"),
                            ("halpha_table_sha256","stale"),("xray_table_sha256","stale"),
                            ("spacing_kpc",[10.,10.,10.]),("nx",[6,4,8]))
            stale = cp(out,joinpath(tmp,"stale_$key.h5"))
            h5open(stale,"r+") do f
                attrs(f)[key]=value
            end
            @test_throws ErrorException readcache(stale)
        end
        irregular=cp(out,joinpath(tmp,"coordinates.h5"))
        h5open(irregular,"r+") do f
            f["y_kpc"][2] = maps.y_kpc[2]+0.1
        end
        @test_throws ErrorException readcache(irregular)
    end
end
