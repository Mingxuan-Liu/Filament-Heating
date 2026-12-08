using Test, Random
include(joinpath(@__DIR__,"..","production","large_magnetic_spectrum.jl"))

# Shuffle native block order and separate magnetic components across datasets.
# These files carry no density, pressure or velocity. Even and odd grids cover
# the x half-spectrum weights and both kz Nyquist/sign conventions.
function magnetic_fixture(dir,n,mb1; level=0, seed=30)
    rng = MersenneTwister(seed)
    path = joinpath(dir,"magnetic_$n.h5")
    root = n ÷ (2^level)
    nc = n÷mb1
    block_positions = shuffle(rng,vec(collect(CartesianIndices((nc,nc,nc)))))
    loc = hcat([collect(Tuple(pos).-1) for pos in block_positions]...)
    nb = length(block_positions)
    fields = [randn(rng,Float32,n,n,n) for i in 1:3]
    fields[1] .+= 4
    for k in 1:n, j in 1:n, i in 1:n
        fields[2][i,j,k] += 2cospi(2(i-1)/n) + 3cospi(2(j-1)/n)
        fields[3][i,j,k] += cospi(2(n÷2)*(k-1)/n)
    end
    h5open(path,"w") do f
        a = attrs(f)
        a["DatasetNames"]=["Bset","Bextra"]; a["NumVariables"]=[2,1]
        a["VariableNames"]=["Bcc3","Bcc1","Bcc2"]
        a["RootGridSize"]=fill(root,3); a["MeshBlockSize"]=fill(mb1,3)
        a["Time"]=5.0; a["Coordinates"]="cartesian"; a["NumMeshBlocks"]=nb
        f["Levels"]=fill(level,nb); f["LogicalLocations"]=loc
        for d in 1:3
            f["x$(d)f"]=[8.0/n*(loc[d,b]*mb1+t) for t in 0:mb1,b in 1:nb]
        end
        for (ds,indices) in (("Bset",(3,1)),("Bextra",(2,)))
            raw=Array{Float32}(undef,mb1,mb1,mb1,nb,length(indices))
            for (v,c) in enumerate(indices), b in 1:nb
                ranges=ntuple(d->(loc[d,b]*mb1+1):((loc[d,b]+1)*mb1),3)
                raw[:,:,:,b,v]=view(fields[c],ranges...)
            end
            f[ds]=raw
        end
    end
    p=(nx1=root,nx2=root,nx3=root,Lx1=8.,Lx2=8.,Lx3=8.,
       x1min=0.,x2min=0.,x3min=0.,x1max=8.,x2max=8.,x3max=8.)
    (path,p,fields)
end

@testset "Exact magnetic-only slab FFT" begin
    @test fourier_cell_count_squared(2048^3)==2.0^66
    @test magnetic_spectrum_memory((2048,2048,2048),24).total_bytes < 80*2^30
    FFTW.set_num_threads(1)
    mktempdir() do dir
        for (n,m,l) in ((24,4,1),(15,5,0))
            path,p,fields=magnetic_fixture(dir,n,m;level=l)
            result=native_magnetic_spectrum(path,p;expected_grid=n,expected_time=5.,workers=min(3,Threads.nthreads()))
            # Three-dimensional FFT with full k-grid, independent assembly order.
            k,e,edges=turb_spectrum(p,Dict("Bcc$c"=>fields[c] for c in 1:3),:magnetic;return_edges=true)
            @test result.k_edges==edges
            @test result.kn≈k.*(8/(2π)) rtol=1e-15
            @test result.magnetic_shell_energy≈e rtol=3e-12
            @test result.real_energy≈0.5sum(mean(abs2,Float64.(f)) for f in fields) rtol=3e-14
            @test result.dc_energy≈0.5sum(mean(Float64.(f))^2 for f in fields) rtol=3e-14
            @test result.parseval_error<=1e-12*result.real_energy
            @test result.fft_workers==min(3,Threads.nthreads())
            @test_throws ErrorException native_magnetic_spectrum(path,p;expected_grid=n+1,expected_time=5.)
            @test_throws ErrorException native_magnetic_spectrum(path,p;expected_grid=n,expected_time=4.)
            @test_throws ErrorException native_magnetic_spectrum(path,p;expected_grid=n,expected_time=5.,memory_limit_bytes=4096)
            h5open(path,"r+") do f
                f["Bset"][1,1,1,1,1]=Float32(NaN)
            end
            @test_throws ErrorException native_magnetic_spectrum(path,p;expected_grid=n,expected_time=5.)
        end
    end
end
