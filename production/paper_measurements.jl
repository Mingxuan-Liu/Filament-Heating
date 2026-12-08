# Report the instantaneous cold-gas fractions and heating budget from one saved state.
const TE_LATEST_STARTED = time()
include(joinpath(@__DIR__, "temperature_energetics_reduce.jl"))
include(joinpath(@__DIR__, "tools", "temperature_energetics_report.jl"))

"""Choose the unique latest out2 state by saved HDF5 Time, never filename order.
Unreadable/nonfinite headers and equal latest times fail rather than silently
substituting an older state. Only small metadata are read during selection.
"""
function te_latest_snapshot(dir, run, eddy_time)
    isfinite(eddy_time) && eddy_time > 0 || error("Invalid eddy time")
    files=filter(f->startswith(f,run*".out2.") && endswith(f,".athdf"),readdir(dir))
    isempty(files) && error("No out2 snapshots for $run in $dir")
    states=NamedTuple[]
    for file in files
        m=match(r"^\d+$",chopsuffix(chopprefix(file,run*".out2."),".athdf"))
        m===nothing && error("Malformed snapshot filename: $file")
        t=h5open(joinpath(dir,file),"r") do f; Float64(read_attribute(f,"Time")); end
        isfinite(t) && t>=0 || error("Invalid saved Time in $file")
        push!(states,(file=file,index=parse(Int,m.match),t_code=t,t_eddy=t/eddy_time))
    end
    sort!(states;by=s->s.t_code)
    length(states)>1 && states[end-1].t_code==states[end].t_code && error("Ambiguous latest saved time")
    snap=last(states)
    snap.t_eddy>=SAT_T_EDDY || error("Latest snapshot is before t/t_eddy = $SAT_T_EDDY")
    snap
end

"""Conservative streamed-memory estimate, not a measured peak or full-volume allocation.
Reserve 8 GiB for Julia plus 256 bytes per resident batch cell (including
temporary arrays and GC headroom), coordinates and block-validation metadata.
Use at most half physical RAM; never use transient Sys.free_memory().
"""
function te_latest_memory(mb, nb, batch_blocks; total_memory=Sys.total_memory())
    all(>(0),mb) && nb>0 && batch_blocks>0 || error("Invalid block layout/batch size")
    cells=prod(Float64.(mb))*min(nb,batch_blocks)
    estimate=8.0*2^30 + 256cells + nb*(512.0+32sum(mb .+ 1))
    budget=0.5total_memory
    estimate<=budget || error("Streamed memory estimate $(estimate/2^30) GiB exceeds half-node budget $(budget/2^30) GiB; reduce batch blocks")
    (;estimated_bytes=estimate,budget_bytes=budget,resident_batch_cells=Int(cells))
end

te_input_stamp(path) = (bytes=filesize(path),mtime=stat(path).mtime)

function te_latest_quarantine(path)
    quarantine=mktempdir(dirname(path);prefix=basename(path)*".rejected-",cleanup=false)
    for p in (path,(replace(path,".h5"=>"_$(b).tsv") for b in ("primary","double","shifted"))...)
        isfile(p) && mv(p,joinpath(quarantine,basename(p)))
    end
    quarantine
end

function te_latest_record(path, record)
    mkpath(dirname(path))
    open(path*".tmp","w") do io; TOML.print(io,record); end
    mv(path*".tmp",path;force=true)
end

function paper_measurements_latest(;run="1024_eta8e-4",expected_grid=1024,
                                      batch_blocks=8,force=false,preflight_only=false,output_dir=nothing)
    expected_grid>0 && batch_blocks>0 || error("Expected grid and batch blocks must be positive")
    configure_runtime()
    params=run_params(run);dir=resolve_job_dir(run)
    snap=te_latest_snapshot(dir,run,eddy_turnover_time(params))
    source=joinpath(dir,snap.file)
    grid=athdf_grid(source)
    grid.nx==(expected_grid,expected_grid,expected_grid) || error("Expected $(expected_grid)^3, found $(grid.nx)")
    memory=h5open(source,"r") do f
        te_latest_memory(Tuple(Int.(read_attribute(f,"MeshBlockSize"))),Int(read_attribute(f,"NumMeshBlocks")),batch_blocks)
    end
    te_preflight(source,params)
    # Freeze one selected identity before reading fields. A growing snapshot or
    # history is rejected instead of mixing input versions within a reduction.
    input_paths=[source,athinput_path(run),find_cool_table(dir)]
    append!(input_paths,[joinpath(dir,f) for f in readdir(dir) if endswith(f,".hst")])
    stamps=Dict(p=>te_input_stamp(p) for p in input_paths)
    record=Dict{String,Any}("run"=>run,"snapshot"=>snap.index,"snapshot_file"=>snap.file,
        "time_code"=>snap.t_code,"time_eddy"=>snap.t_eddy,"grid"=>collect(grid.nx),
        "selection"=>"Unique latest out2 HDF5 Time; one instantaneous snapshot only",
        "temporal_averaging"=>false,"product"=>"measurements","batch_blocks"=>batch_blocks,
        "memory_estimate_bytes"=>memory.estimated_bytes,"memory_budget_bytes"=>memory.budget_bytes,
        "resident_batch_cells"=>memory.resident_batch_cells,"snapshot_bytes"=>filesize(source),
        "threads"=>Threads.nthreads(),"created_utc"=>string(now(UTC)),"status"=>"preflight passed",
        "account"=>get(ENV,"SLURM_JOB_ACCOUNT","local"),"partition"=>get(ENV,"SLURM_JOB_PARTITION","local"),
        "job_id"=>get(ENV,"SLURM_JOB_ID","local"),
        "startup_preflight_seconds"=>time()-TE_LATEST_STARTED)
    manifest=joinpath(CACHE_DIR,run,"temperature_energetics","latest_measurements.toml")
    te_latest_record(manifest,record)
    @info "Latest-only energetics preflight" run snapshot=snap.file time=snap.t_code grid=grid.nx memory_GiB=memory.estimated_bytes/2^30
    preflight_only && return manifest
    t=time()
    path=reduce_temperature_energetics_snapshot(run,snap;force,batch_blocks)
    record["reduction_seconds"]=time()-t
    if !all(isfile(p) && te_input_stamp(p)==s for (p,s) in stamps)
        # A newly written cache could otherwise pass its after-the-read source
        # hash while containing a mixed input version. Preserve it for inspection
        # under a rejected name, never at a reusable completed-cache path.
        record["status"]="rejected: input changed during reduction"
        record["rejected_cache_directory"]=te_latest_quarantine(path)
        te_latest_record(manifest,record)
        error("Input changed during reduction; cache quarantined and no report accepted")
    end
    cache=load_temperature_energetics(path)
    m=cache["metadata"]
    m["run"]==run && m["snapshot"]==snap.index && m["time"]==snap.t_code || error("Cache identity mismatch")
    m["selection"]=record["selection"]
    m["temporal_averaging"]=false
    m["latest_entrypoint_sha256"]=te_sha(@__FILE__)
    # Replace only the campaign-selection metadata, leaving every additive value
    # and the validated reducer/source hashes intact.
    h5open(path*".tmp","w") do f; te_write_tree(f,cache); end
    mv(path*".tmp",path;force=true)
    record["cache_path"]=abspath(path)
    record["cache_sha256"]=te_sha(path)
    record["history_validation"]=cache["validation"]["history"]["status"]
    record["performance"]=m["performance"]
    record["source_hashes"]=Dict(k=>v["sha256"] for (k,v) in m["sources"])
    record["code_sha256"]=te_code_hash()
    record["report_sources"]=Dict(p=>te_sha(joinpath(REPO_ROOT,p)) for p in
        ("production/paper_measurements.jl", "production/tools/temperature_energetics_report.jl",
         "Project.toml", "Manifest.toml"))
    report=write_paper_measurements(cache; output_dir)
    record["report_path"]=abspath(report)
    record["report_sha256"]=te_sha(report)
    record["process_peak_rss_bytes"]=Sys.maxrss()
    record["total_entrypoint_seconds"]=time()-TE_LATEST_STARTED
    record["status"]="complete"
    te_latest_record(manifest,record)
    @info "Single-snapshot measurements complete" report manifest
    report
end

function paper_measurements_main(args=ARGS)
    run="1024_eta8e-4";expected_grid=1024;batch_blocks=8;force=false;preflight_only=false
    cache=nothing; code_hash=nothing; output_dir=nothing
    i=1
    while i<=length(args)
        a=args[i]
        if a in ("--run","--expected-grid","--batch-blocks","--cache","--code-hash","--out")
            i+=1;i<=length(args) || error("Missing value for $a")
            if a=="--run";run=args[i]
            elseif a=="--expected-grid";expected_grid=parse(Int,args[i])
            elseif a=="--batch-blocks";batch_blocks=parse(Int,args[i])
            elseif a=="--cache";cache=args[i]
            elseif a=="--code-hash";code_hash=args[i]
            else;output_dir=args[i];end
        elseif a=="--force";force=true
        elseif a=="--preflight-only";preflight_only=true
        else;error("Unknown option $a; use a cache or only the latest single snapshot")
        end
        i+=1
    end
    if !isnothing(cache)
        (force || preflight_only) && error("--force and --preflight-only require raw input")
        d=isnothing(code_hash) ? load_temperature_energetics(cache) :
            load_temperature_energetics(cache; expected_code_hash=code_hash)
        return write_paper_measurements(d; output_dir)
    end
    isnothing(code_hash) || error("--code-hash is only available with --cache")
    paper_measurements_latest(;run,expected_grid,batch_blocks,force,preflight_only,output_dir)
end

abspath(PROGRAM_FILE)==(@__FILE__) && println(paper_measurements_main())
