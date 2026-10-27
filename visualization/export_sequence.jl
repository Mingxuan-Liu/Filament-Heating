# Export saved states in chronological order using the single-snapshot kernel.
include(joinpath(@__DIR__, "export_volume.jl"))

function ordered_snapshots(paths)
    records=[(path=abspath(p),time=h5open(f->Float64(read_attribute(f,"Time")),p,"r")) for p in paths]
    isempty(records) && error("No Athena HDF5 snapshots found")
    all(r->isfinite(r.time),records) || error("Nonfinite snapshot time")
    sort!(records;by=r->r.time)
    all(diff([r.time for r in records]).>0) || error("Duplicate snapshot times/output streams; select --stream out2 explicitly")
    records
end

function sequence_plan(run,out;input=nothing,edge=128,web_size=128,stream=nothing,export_web=true)
    out=abspath(out);mkpath(out); control=joinpath(out,"sequence.toml")
    if isfile(control)
        seq=TOML.parsefile(control)
        seq["run"]==run && seq["piece_edge"]==edge && seq["web_size"]==web_size || error("Sequence options changed; use a new output directory")
        get(seq,"stream","")==something(stream,"") || error("Sequence stream changed")
        get(seq,"export_web",true)==export_web || error("Sequence browser setting changed")
        input===nothing || abspath(input)==seq["input"] || error("Sequence input deck changed")
        seq["driver_sha256"]==file_sha(@__FILE__) || error("Sequence driver changed; use a new output directory")
        for entry in seq["snapshots"]
            p=TOML.parsefile(joinpath(out,entry["directory"],"plan.toml"));validate_plan(p)
            p["id"]==entry["id"] || error("Snapshot plan changed")
        end
        println("Reusing pinned sequence of $(length(seq["snapshots"])) snapshots")
        return seq
    end
    job=resolve_job_dir(run)
    candidates=filter(p->occursin(r"\.athdf4?$",p),readdir(job;join=true))
    if stream!==nothing
        occursin(r"^out\d+$",stream) || error("Use an output stream such as out2")
        candidates=filter(p->occursin("."*stream*".",basename(p)),candidates)
    end
    records=ordered_snapshots(candidates)
    entries=Dict{String,Any}[]; reference=nothing
    for (i,r) in enumerate(records)
        directory=joinpath("snapshots",@sprintf("snap%05d",i-1))
        p=volume_plan(run;snapshot=r.path,input,out=joinpath(out,directory),edge,web_size,export_web)
        if reference===nothing
            reference=p
        else
            all(p[k]==reference[k] for k in ["grid","origin_kpc","spacing_kpc","units","config_hash","halpha_table_sha256"]) || error("Sequence geometry/units/emission model changed")
        end
        push!(entries,Dict("directory"=>directory,"id"=>p["id"],"snapshot"=>basename(r.path),
            "time_code"=>p["time_code"],"time_eddy"=>p["time_eddy"]))
    end
    seq=Dict("schema"=>1,"run"=>run,"input"=>reference["input"],"piece_edge"=>edge,"web_size"=>web_size,
             "stream"=>something(stream,""),"export_web"=>export_web,"snapshots"=>entries,"driver_sha256"=>file_sha(@__FILE__))
    seq["id"]=bytes2hex(sha256(json_value(seq)));write_toml(control,seq)
    gib=4length(VOLUME_FIELDS)*prod(reference["grid"])*length(entries)/2.0^30
    println("Pinned $(length(entries)) snapshots, t=$(first(records).time) to $(last(records).time); native arrays ≈ $(round(gib;digits=2)) GiB plus overlap/runtime products")
    seq
end

function sequence_main(args=ARGS)
    opts=Dict("run"=>"1024_eta8e-4","stage"=>"all","piece-edge"=>"128","web-size"=>"128");i=1
    while i<=length(args)
        a=args[i]
        if a in ["-h","--help"]
            println("julia --project=. visualization/export_sequence.jl RUN --out DIR [--stream out2] [--input DECK] [--piece-edge 128] [--web-size 128] [--no-web] [--stage plan|pieces|finalize|all]");return
        elseif a=="--no-web"
            opts["no-web"]="true"
        elseif startswith(a,"--")
            k=a[3:end];k in ["run","out","input","stage","piece-edge","web-size","stream","rank","workers"] || error("Unknown option $a")
            i+=1;i<=length(args)||error("Missing value for $a");opts[k]=args[i]
        else
            opts["run"]=a
        end
        i+=1
    end
    haskey(opts,"out")||error("--out is required")
    stage=opts["stage"];stage in ["all","plan","pieces","finalize"]||error("Invalid stage")
    out=abspath(opts["out"])
    if stage in ["all","plan"]
        sequence_plan(opts["run"],out;input=get(opts,"input",nothing),stream=get(opts,"stream",nothing),
            edge=parse(Int,opts["piece-edge"]),web_size=parse(Int,opts["web-size"]),export_web=!haskey(opts,"no-web"))
    end
    seq=TOML.parsefile(joinpath(out,"sequence.toml"))
    seq["driver_sha256"]==file_sha(@__FILE__)||error("Sequence driver changed")
    if stage in ["all","pieces"]
        rank=parse(Int,get(opts,"rank",get(ENV,"PMI_RANK",get(ENV,"OMPI_COMM_WORLD_RANK","0"))))
        workers=parse(Int,get(opts,"workers",get(ENV,"PMI_SIZE",get(ENV,"OMPI_COMM_WORLD_SIZE","1"))))
        stage=="all" && workers>1 && error("Use separate plan, parallel pieces, finalize stages")
        parse(Int,get(ENV,"SLURM_NTASKS","1"))>1 && workers==1 && stage=="pieces" && error("MPI rank environment missing")
        for entry in seq["snapshots"];export_pieces(joinpath(out,entry["directory"]);rank,workers);end
    end
    if stage in ["all","finalize"]
        for entry in seq["snapshots"];finalize_volume(joinpath(out,entry["directory"]));end
        write_json(joinpath(out,"sequence.json"),Dict("schema"=>1,"id"=>seq["id"],"run"=>seq["run"],
            "snapshots"=>seq["snapshots"],"selection"=>"All selected saved snapshots ordered by strictly increasing HDF5 Time; original selection pinned on resume."))
    end
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) && sequence_main()
