# Magnetic-only reduction of a native, uniformly tiled periodic Cartesian mesh.
# Load after runs.jl in production. No cache writes or other field reads here.
using FFTW, HDF5
using LinearAlgebra: mul!, transpose!
isdefined(@__MODULE__, :native_uniform_grid) || include(joinpath(@__DIR__, "..", "file_reader.jl"))
isdefined(@__MODULE__, :turbulence_shell_edges) || include(joinpath(@__DIR__, "..", "field_deriver.jl"))

const SPECTRUM_B_FIELDS = ("Bcc1", "Bcc2", "Bcc3")

"""Peak working-set estimate in bytes. Includes a runtime/HDF5 reserve and per-worker FFT scratch."""
function magnetic_spectrum_memory(nx::NTuple{3,Int}, workers::Integer)
    n1,n2,n3 = nx
    half = n1 ÷ 2 + 1
    global_bytes = sizeof(ComplexF64) * half * n2 * n3
    xy_bytes = sizeof(Float64) * n1 * n2
    kz_bytes = sizeof(ComplexF64) * n3 * half
    # The real plane and transposed complex plane both persist. Allow twice the
    # larger plane for native FFTW scratch, and 4 MiB per worker for overhead.
    worker_bytes = xy_bytes + kz_bytes + 2max(xy_bytes,kz_bytes) + 4*2^20
    fixed_bytes = global_bytes + 4*2^30  # runtime, grid metadata, bounded HDF5 batches, GC
    return (; global_bytes, worker_bytes, fixed_bytes, total_bytes=fixed_bytes+workers*worker_bytes)
end

# HDF5 discovers the element type at run time. Keep the per-cell loop behind a
# function barrier so its native type and strides specialize once per batch.
function unpack_magnetic_batch!(real_grid, raw, grid, blocks)
    mb = grid.mb
    sum_field = sum_sq = 0.0
    for (b,global_b) in enumerate(blocks)
        i0,j0,k0 = ntuple(d->grid.loc[d,global_b]*mb[d],3)
        s = ss = 0.0
        @inbounds for k in 1:mb[3], j in 1:mb[2]
            @simd for i in 1:mb[1]
                x = Float64(raw[i,j,k,b])
                real_grid[i0+i,j0+j,k0+k] = x
                s += x
                ss += x*x
            end
        end
        sum_field += s
        sum_sq += ss
    end
    return sum_field,sum_sq
end

"""Assemble only this component into the padded real view; accumulate independent spatial moments."""
function load_magnetic_component!(real_grid, f, grid, component)
    ds_name,v = grid.fields[component]
    mb = grid.mb
    ds = f[ds_name]
    try
        nbytes = prod(mb)*sizeof(eltype(ds))
        nbytes <= 64*2^20 || error("A single magnetic meshblock exceeds the 64 MiB read budget")
        batch = min(grid.nb, (64*2^20) ÷ nbytes)
        sum_field = sum_sq = 0.0
        for first_block in 1:batch:grid.nb
            blocks = first_block:min(first_block+batch-1,grid.nb)
            raw = ds[:,:,:,blocks,v]
            s,ss = unpack_magnetic_batch!(real_grid,raw,grid,blocks)
            sum_field += s
            sum_sq += ss
        end
        isfinite(sum_field) && isfinite(sum_sq) || error("Nonfinite saved component $component")
        return sum_field,sum_sq
    finally
        close(ds)
    end
end

# The full frequency corner and fundamental agree with the broadcast K grid of
# turb_spectrum. Only three linear-sized frequency vectors are needed.
function native_magnetic_shells(nx, lengths)
    n1,n2,n3 = nx
    kx = 2π .* rfftfreq(n1,n1/lengths[1])
    ky = 2π .* fftfreq(n2,n2/lengths[2])
    kz = 2π .* fftfreq(n3,n3/lengths[3])
    kmin = min(abs(kx[2]),abs(ky[2]),abs(kz[2]))
    kmax = sqrt(maximum(abs2,kx)+maximum(abs2,ky)+maximum(abs2,kz))
    edges = turbulence_shell_edges(kmin,kmax)
    return (; kx2=kx.^2, ky2=ky.^2, kz2=kz.^2, k_edges=edges,
            log_edges=log10.(edges), kn=sqrt.(edges[1:end-1].*edges[2:end]) .* (lengths[1]/(2π)))
end

# Along either arm of kz the radius increases monotonically. Find the contiguous
# interval of that arm belonging to each shell by binary search. The comparison
# uses the same sqrt, argument order, log10 and left-inclusive edge as turb_spectrum.
@inline function first_mode_at_edge(kxy2, kz2, target, top)
    low = 0
    high = top+1
    while low < high
        m = (low+high) ÷ 2
        radius = sqrt(kxy2+kz2[m+1])
        if radius == 0 || log10(radius) < target
            low = m+1
        else
            high = m
        end
    end
    low
end

function accumulate_magnetic_plane!(shells, fft_z, j, geom, n1, N_squared)
    nz,nh = size(fft_z)
    top = nz ÷ 2
    for i in 1:nh
        xy2 = geom.kx2[i]+geom.ky2[j]
        weight = i==1 || (iseven(n1) && i==nh) ? 1.0 : 2.0
        factor = 0.5*weight/N_squared
        left = first_mode_at_edge(xy2,geom.kz2,geom.log_edges[1],top)
        @inbounds for b in eachindex(shells)
            right = first_mode_at_edge(xy2,geom.kz2,geom.log_edges[b+1],top)
            e = 0.0
            # Positive arm incl. kz=0 and (for even nz) the sole Nyquist.
            @simd for m in left:right-1
                e += abs2(fft_z[m+1,i])
            end
            # Negative arm; skip the two self-paired endpoints.
            @simd for m in max(left,1):min(right-1,(nz-1)÷2)
                e += abs2(fft_z[nz-m+1,i])
            end
            shells[b] += e*factor
            left = right
        end
    end
    nothing
end

"""
    native_magnetic_spectrum(path, params; expected_grid, expected_time, workers, memory_limit_bytes)

Compute native Appendix A shell energies from Bcc1--3 alone. Effective cubic
dimensions and saved HDF5 time must match the selection. `memory_limit_bytes`
is the maximum estimated working set of this single process, including reserves.
`workers` is an upper bound on concurrently executing single-thread FFTW plans.
The only global volume is a reusable ComplexF64 half-grid. Its padded real view
holds one saved component until its x-y plane transforms overwrite it.
"""
function native_magnetic_spectrum(path::AbstractString, params; expected_grid::Integer,
        expected_time::Real, workers::Integer=min(24, Threads.nthreads()),
        memory_limit_bytes::Integer=floor(Int,0.8Sys.total_memory()))
    expected_grid > 1 && isfinite(expected_time) || error("Invalid snapshot selection")
    1 <= workers <= Threads.nthreads() || error("Worker count must fit the Julia thread pool")
    0 < memory_limit_bytes <= Sys.total_memory() || error("Invalid single-node memory limit")
    input = String(path)
    grid_meta = athdf_grid(input)
    nx = grid_meta.nx
    nx == (expected_grid,expected_grid,expected_grid) || error("Expected effective $(expected_grid)³, found $nx")
    n1,n2,n3 = nx
    nh = n1÷2+1
    cap = min(workers,n2,n3)
    m = magnetic_spectrum_memory(nx,cap)
    m.fixed_bytes+m.worker_bytes <= memory_limit_bytes ||
        error("Insufficient memory for a magnetic half-grid and one FFT worker")
    used = safe_ntasks(m.worker_bytes; mem_fraction=memory_limit_bytes/Sys.total_memory(),
              reserved=m.fixed_bytes, cap, what="magnetic spectrum FFT slab")
    estimate = magnetic_spectrum_memory(nx,used).total_bytes
    estimate <= memory_limit_bytes || error("Magnetic spectrum exceeds the single-node memory budget")
    return h5open(input,"r") do f
        time = Float64(read_attribute(f,"Time"))
        time == expected_time || error("Expected saved time $expected_time, found $time")
        grid = native_uniform_grid(f,input,params,SPECTRUM_B_FIELDS)
        lengths = (params.Lx1,params.Lx2,params.Lx3)
        geom = native_magnetic_shells(nx,lengths)
        @info "Native magnetic FFT" input nx used estimated_GiB=round(estimate/2^30;digits=2)
        half_grid = Array{ComplexF64}(undef,nh,n2,n3)
        padded = reinterpret(Float64,half_grid)
        # A real input plane is first copied aside; the transform writes back to
        # the same global plane as a packed complex half-spectrum, never aliasing
        # its FFT input. The second pass gathers one ky slice into contiguous z
        # pencils; after its 1-D transforms it is reduced immediately.
        xy = [Matrix{Float64}(undef,n1,n2) for w in 1:used]
        zbuf = [Matrix{ComplexF64}(undef,n3,nh) for w in 1:used]
        # Subsequent planes are SIMD-aligned if their byte stride is a multiple
        # of 64; use a general alignment plan on the small odd-grid case.
        xy_flags = (nh*n2*sizeof(ComplexF64))%64 == 0 ? FFTW.ESTIMATE : FFTW.ESTIMATE|FFTW.UNALIGNED
        xyplan = plan_rfft(xy[1],(1,2);flags=xy_flags,num_threads=1)
        zplan = plan_fft!(zbuf[1],(1,);flags=FFTW.ESTIMATE,num_threads=1)
        shells = [zeros(length(geom.kn)) for w in 1:used]
        dc_energy = real_energy = 0.0
        cells = prod(nx)
        N_squared = fourier_cell_count_squared(cells)
        for field in SPECTRUM_B_FIELDS
            raw_sum,raw_sq = load_magnetic_component!(padded,f,grid,field)
            @sync for w in 1:used
                Threads.@spawn for k in w:used:n3
                    copyto!(xy[w],@view(padded[1:n1,:,k]))
                    mul!(@view(half_grid[:,:,k]),xyplan,xy[w])
                end
            end
            dc = Ref(0.0)
            @sync for w in 1:used
                Threads.@spawn for j in w:used:n2
                    transpose!(zbuf[w],@view(half_grid[:,j,:]))
                    mul!(zbuf[w],zplan,zbuf[w])
                    j==1 && (dc[] = 0.5*abs2(zbuf[w][1,1])/N_squared)
                    accumulate_magnetic_plane!(shells[w],zbuf[w],j,geom,n1,N_squared)
                end
            end
            energy = 0.5*raw_sq/cells
            abs(dc[]-0.5*(raw_sum/cells)^2) <= 5e-9*max(energy,floatmin(Float64)) ||
                error("Fourier DC mode disagrees with the saved $field volume mean")
            dc_energy += dc[]
            real_energy += energy
        end
        magnetic_shell_energy = reduce(+,shells)
        parseval_error = abs(sum(magnetic_shell_energy)+dc_energy-real_energy)
        parseval_error <= 5e-9*max(real_energy,floatmin(Float64)) ||
            error("Magnetic spectrum violates Parseval: error $parseval_error, real energy $real_energy")
        return (;geom.kn, geom.k_edges, magnetic_shell_energy, real_energy, dc_energy,
                parseval_error, fft_workers=used, memory_estimate_bytes=estimate)
    end
end
