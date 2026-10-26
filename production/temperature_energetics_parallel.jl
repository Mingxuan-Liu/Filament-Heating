# Compute-only workers. HDF5, hashing, cache writes and CairoMakie stay on the
# caller. A worker owns its reusable scratch and compensated additive sums.
mutable struct TEWorker
    accumulators::NTuple{3,TemperatureEnergetics.Accumulator}
    scratch::Matrix{Float64}
    independent::Vector{Float64}
    min_temperature::Float64
    max_temperature::Float64
    cell_count::Int
    thread_ids::Set{Int}
end

function te_worker_pool(edges,T0,batch_cells;workers=Threads.nthreads(),reserved=8.0*2^30)
    1<=workers<=Threads.nthreads() || error("Workers must be between 1 and Julia's thread count")
    batch_cells>0 || error("Empty resident batch")
    cap=min(workers,batch_cells)
    per_worker=64.0*cld(batch_cells,cap)+2.0^20
    # Reserve the raw arrays, runtime and metadata in addition to worker scratch.
    reserved+per_worker<=0.5Sys.total_memory() || error("Insufficient memory for one energetics worker")
    n=safe_ntasks(per_worker;reserved,mem_fraction=0.5,cap,what="energetics worker")
    # Fewer workers increase each chunk's size; check the final layout again.
    reserved+n*(64.0*cld(batch_cells,n)+2.0^20)<=0.5Sys.total_memory() ||
        error("Energetics worker pool exceeds memory budget")
    [TEWorker(Tuple(TemperatureEnergetics.init_accumulator(;edges=e,T0) for e in edges),
        Matrix{Float64}(undef,cld(batch_cells,n),8),zeros(7),Inf,-Inf,0,Set{Int}()) for _=1:n]
end

te_chunk_range(n,w,nworkers) = (fld((w-1)*n,nworkers)+1):fld(w*n,nworkers)

function te_compute_chunk!(worker,field,widths,mb,first_block,indices,params,table,hp,time_code,start_code)
    isempty(indices) && return
    push!(worker.thread_ids,Threads.threadid())
    n=length(indices)
    T,rho,V,O,N,C,G,tmp=(view(worker.scratch,1:n,j) for j=1:8)
    u=params.units;rate=u.pres_cgs/u.time_cgs;volume_unit=u.length_cgs^3
    rawrho,rawpress,rawohm,rawvisc=field
    @inbounds for (j,linear) in enumerate(indices)
        r=Float64(rawrho[linear])
        T[j]=Float64(rawpress[linear])/r*u.temp_cgs
        rho[j]=r*u.rho_cgs
        O[j]=Float64(rawohm[linear])*rate
        N[j]=Float64(rawvisc[linear])*rate
        index=linear-1
        i=mod(index,mb[1])+1;index=div(index,mb[1])
        k=mod(index,mb[2])+1;index=div(index,mb[2])
        l=mod(index,mb[3])+1;b=div(index,mb[3])+first_block
        V[j]=widths[1][i,b]*widths[2][k,b]*widths[3][l,b]*volume_unit
    end
    te_source_rates!(C,G,T,rho,params,table,hp,time_code,start_code)
    for a in worker.accumulators
        TemperatureEnergetics.update_cells!(a,T,rho,V,O,N,C,G)
    end
    # Independent pairwise sums, not a readback of the binned accumulators.
    worker.independent[1]+=sum(V)
    tmp .= rho .* V;worker.independent[2]+=sum(tmp)
    for (row,values) in ((3,O),(4,N),(6,C),(7,G))
        tmp .= values .* V;worker.independent[row]+=sum(tmp)
    end
    tmp .= (O .+ N) .* V;worker.independent[5]+=sum(tmp)
    worker.min_temperature=min(worker.min_temperature,minimum(T))
    worker.max_temperature=max(worker.max_temperature,maximum(T))
    worker.cell_count+=n
    nothing
end

function te_compute_batch!(pool,field,widths,mb,first_block,params,table,hp,time_code,start_code)
    n=length(first(field));nworkers=length(pool)
    all(length(f)==n for f in field) || error("Mismatched raw batch fields")
    n<=nworkers*size(first(pool).scratch,1) || error("Batch exceeds reserved scratch")
    if nworkers==1
        te_compute_chunk!(only(pool),field,widths,mb,first_block,1:n,params,table,hp,time_code,start_code)
    else
        # @sync waits for all tasks before propagating any error. Failed batches
        # never reach cache publication, and no worker survives an exception.
        @sync for w=1:nworkers
            indices=te_chunk_range(n,w,nworkers)
            Threads.@spawn te_compute_chunk!(pool[w],field,widths,mb,first_block,indices,
                                            params,table,hp,time_code,start_code)
        end
    end
    nothing
end

function te_merge_workers!(ac,pool)
    # Fixed worker order, independent of thread scheduling. Merge additive sums
    # only, then form ratios once; no averaging of per-worker ratios.
    for worker in pool
        for (key,a) in zip(("primary","double","shifted"),worker.accumulators)
            TemperatureEnergetics.merge_accumulators!(ac[key],a)
        end
    end
    Dict(k=>sum(w.independent[j] for w in pool) for (j,k) in enumerate(TemperatureEnergetics.SUM_KEYS))
end
