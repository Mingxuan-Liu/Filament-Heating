# Workers have independent HDF5 read handles and write disjoint atomic pieces.
# No whole-domain primitive arrays; no concurrent HDF5 calls within a process.
include(joinpath(@__DIR__, "..", "parameters.jl"))
include(joinpath(@__DIR__, "..", "emissivity.jl"))
using SHA, TOML, Printf

const VOLUME_FIELDS = ["number_density", "temperature", "plasma_beta", "halpha", "ohmic_heating", "viscous_heating"]
const VOLUME_INPUTS = ["rho", "press", "Bcc1", "Bcc2", "Bcc3", "ohmic_heating", "viscous_heating"]
const VOLUME_REPO = dirname(@__DIR__)
file_sha(path) = bytes2hex(open(sha256, path))
function json_value(x)
    x isa AbstractString && return "\"" * replace(x, '\\'=>"\\\\", '"'=>"\\\"", '\n'=>"\\n", '\r'=>"\\r", '\t'=>"\\t") * "\""
    x isa AbstractDict && return "{" * join([json_value(string(k))*":"*json_value(v) for (k,v) in sort!(collect(x); by=p->string(first(p)))], ",") * "}"
    (x isa AbstractArray || x isa Tuple) && return "[" * join(json_value.(collect(x)), ",") * "]"
    x === nothing && return "null"
    x isa AbstractFloat && !isfinite(x) && error("Nonfinite JSON metadata")
    return string(x)
end
function atomic_write(f::Function, path)
    tmp = path * ".tmp." * string(getpid())
    try
        open(f, tmp, "w"); mv(tmp, path; force=true)
    finally
        isfile(tmp) && rm(tmp)
    end
end
write_toml(path, data) = atomic_write(io->TOML.print(io, data; sorted=true), path)
write_json(path, data) = atomic_write(io->println(io, json_value(data)), path)

"""Metadata-only validation: reject curvilinear, stretched or incomplete grids."""
function volume_grid(path)
    h5open(path, "r") do f
        level = _athdf_level(f, path)
        nx = Int.(read_attribute(f, "RootGridSize")) .* 2^level
        mb = Int.(read_attribute(f, "MeshBlockSize"))
        all(nx .>= 2) && all(nx .% mb .== 0) || error("Expected a 3-D uniform grid")
        loc = Int.(read(f, "LogicalLocations")); counts = nx .÷ mb
        size(loc) == (3,prod(counts)) || error("Missing meshblocks")
        all(d->all(0 .<= loc[d,:] .< counts[d]), 1:3) || error("Meshblock outside grid")
        length(Set(Tuple(loc[:,b]) for b in axes(loc,2))) == prod(counts) || error("Duplicate meshblock")
        if haskey(HDF5.attributes(f), "Coordinates")
            string(read_attribute(f,"Coordinates")) == "cartesian" || error("Only Cartesian coordinates supported")
        end
        origin = zeros(3); spacing = zeros(3)
        for d in 1:3
            faces = read(f, "x$(d)f"); lo, hi = extrema(faces)
            origin[d] = lo; spacing[d] = (hi-lo)/nx[d]
            spacing[d] > 0 || error("Invalid domain")
            for b in axes(loc,2), i in 1:(mb[d]+1)
                expected = lo + (loc[d,b]*mb[d]+i-1)*spacing[d]
                isapprox(faces[i,b], expected; atol=spacing[d]*2e-4, rtol=1e-6) || error("Nonuniform Cartesian spacing")
            end
        end
        mapping = Dict{String,Any}(); q=1
        vars = String.(read_attribute(f,"VariableNames"))
        for (ds,n) in zip(read_attribute(f,"DatasetNames"),read_attribute(f,"NumVariables"))
            for v in 1:n
                mapping[vars[q]] = (String(ds),v); q+=1
            end
        end
        missing = filter(k->!haskey(mapping,k), VOLUME_INPUTS)
        isempty(missing) || error("Snapshot lacks required saved fields: $(join(missing, ", ")). Heating must use solver outputs, not reconstructed derivatives.")
        return (;nx,mb,loc,origin,spacing,mapping,level,time=Float64(read_attribute(f,"Time")))
    end
end
function select_volume_snapshot(job;stream=nothing)
    candidates=filter(p->occursin(r"\.athdf4?$",p), readdir(job;join=true))
    if stream !== nothing
        occursin(r"^out\d+$", stream) || error("Use an output stream such as out2")
        candidates=filter(p->occursin("."*stream*".",basename(p)),candidates)
    end
    isempty(candidates) && error("No Athena HDF5 snapshots in $job for the selected stream")
    times=[h5open(f->Float64(read_attribute(f,"Time")),p,"r") for p in candidates]
    all(isfinite,times) || error("Nonfinite snapshot time")
    latest=findall(==(maximum(times)),times)
    length(latest)==1 || error("Latest time has several output streams; select --snapshot explicitly")
    return candidates[only(latest)]
end
function volume_plan(run; snapshot=nothing, input=nothing, out, edge=128, web_size=128, stream=nothing, export_web=true)
    job = abspath(resolve_job_dir(run))
    if input === nothing
        inputs = filter(p->startswith(basename(p),"athinput") && isfile(p), readdir(job;join=true))
        length(inputs)==1 || error("Expected one athinput; select explicitly with --input")
        input=only(inputs)
    end
    input=abspath(input); params=SimulationParameters(input)
    snapshot === nothing && (snapshot=select_volume_snapshot(job;stream))
    snapshot=abspath(snapshot); g=volume_grid(snapshot)
    expected_root=[params.nx1,params.nx2,params.nx3]
    g.nx.÷2^g.level==expected_root || error("Input deck root grid disagrees with snapshot metadata")
    expected_lo=[params.x1min,params.x2min,params.x3min]
    expected_hi=[params.x1max,params.x2max,params.x3max]
    isapprox(g.origin,expected_lo) && isapprox(g.origin.+g.spacing.*g.nx,expected_hi) || error("Input deck domain disagrees with snapshot coordinates")
    edge>=2 && web_size>0 || error("Piece edge must be >= 2 and web size positive")
    all(g.nx .% edge .!= 1) || error("Piece edge would leave a one-point VTK extent; choose another edge")
    all(g.nx .% web_size .== 0) || error("--web-size must divide every effective grid dimension")
    factor=g.nx .÷ web_size
    all(edge .% factor .== 0) || error("--piece-edge must be divisible by each web coarsening factor")
    cfg=load_emission_config(); tables=load_emission_tables(cfg)
    tables.prescription=="schure_fi" || error("Use fiducial schure_fi for this presentation workflow")
    isapprox(params.units.length_cgs, cfg["units"]["L_unit_cgs"]) || error("Length convention mismatch")
    deps=[input, cfg.path, tables.halpha.path, joinpath(VOLUME_REPO,"Manifest.toml"),
          joinpath(VOLUME_REPO,"parameters.jl"),joinpath(VOLUME_REPO,"emissivity.jl"),
          joinpath(VOLUME_REPO,"file_reader.jl"),joinpath(VOLUME_REPO,"machine.jl"),@__FILE__]
    st=stat(snapshot)
    p=Dict{String,Any}("schema"=>2,"run"=>run,"snapshot"=>snapshot,"input"=>input,"stream"=>something(stream,""),
        "snapshot_bytes"=>st.size,"snapshot_mtime"=>st.mtime,"time_code"=>g.time,
        "time_eddy"=>g.time/eddy_turnover_time(params),"grid"=>g.nx,"level"=>g.level,
        "origin_kpc"=>g.origin .* params.units.length_kpc,
        "spacing_kpc"=>g.spacing .* params.units.length_kpc,"piece_edge"=>edge,
        "web_size"=>web_size,"web_factor"=>factor,"export_web"=>export_web,"config_hash"=>cfg.hash,
        "halpha_table_sha256"=>file_sha(tables.halpha.path),
        "dependencies"=>Dict(abspath(d)=>file_sha(d) for d in deps),
        "units"=>Dict("n_cgs"=>params.units.n_cgs,"temp_cgs"=>params.units.temp_cgs,
                      "length_cgs"=>params.units.length_cgs,"NE_NH_PER_NTOT2"=>NE_NH_PER_NTOT2,
                      "heating_cgs"=>params.units.pres_cgs / params.units.time_cgs))
    p["id"]=bytes2hex(sha256(json_value(p)))
    out=abspath(out); mkpath(out); planfile=joinpath(out,"plan.toml")
    if isfile(planfile)
        TOML.parsefile(planfile)["id"]==p["id"] || error("Existing export has different provenance; use a new --out directory")
    else
        write_toml(planfile,p)
    end
    np=prod(cld.(g.nx,edge))
    println("Selected $(basename(snapshot)), t=$(g.time), grid=$(g.nx), $np pieces")
    println("Six native Float32 log fields: $(round(4length(VOLUME_FIELDS)*prod(g.nx)/2.0^30;digits=2)) GiB + shared-point overlap")
    println("Per worker array budget ≈ $(round(96*(edge+1)^3/2.0^20;digits=1)) MiB + Julia/runtime/HDF5; no full cube")
    return p
end
function validate_plan(p)
    st=stat(p["snapshot"])
    st.size==p["snapshot_bytes"] && st.mtime==p["snapshot_mtime"] || error("Snapshot changed since planning")
    all(file_sha(f)==s for (f,s) in p["dependencies"]) || error("Export dependency changed; create a new export")
end
function pieces(p)
    nx=p["grid"]; e=p["piece_edge"]
    # Owned samples appear once in statistics/coarsening; VTK intervals share
    # the next piece's first sample to avoid missing interpolation seams.
    return [(lo=[x,y,z],hi=min.([x,y,z].+e.-1,nx.-1),point_hi=min.([x,y,z].+e,nx.-1))
            for z in 0:e:(nx[3]-1) for y in 0:e:(nx[2]-1) for x in 0:e:(nx[1]-1)]
end
piece_name(i)=@sprintf("piece_%05d",i)
function read_region(f,g,lo,hi)
    dims=Tuple(hi.-lo.+1)
    result=Dict(k=>Array{Float32}(undef,dims) for k in VOLUME_INPUTS)
    datasets=Dict(ds=>f[ds] for ds in unique([g.mapping[k][1] for k in keys(result)]))
    try
        for b in axes(g.loc,2)
            b0=g.loc[:,b].*g.mb; b1=b0.+g.mb.-1
            l=max.(lo,b0); h=min.(hi,b1); all(l.<=h) || continue
            dst=Tuple((l[d]-lo[d]+1):(h[d]-lo[d]+1) for d in 1:3)
            src=Tuple((l[d]-b0[d]+1):(h[d]-b0[d]+1) for d in 1:3)
            for (k,arr) in result
                ds,v=g.mapping[k]; arr[dst...]=datasets[ds][src...,b,v]
            end
        end
    finally
        foreach(close,values(datasets))
    end
    return result
end
function derive_volume(raw, params, table; clamp_below=true)
    fields=[similar(raw["rho"]) for _ in VOLUME_FIELDS]
    rho,press,b1,b2,b3=(raw[k] for k in ["rho","press","Bcc1","Bcc2","Bcc3"])
    ohm,visc=raw["ohmic_heating"],raw["viscous_heating"]
    rate_cgs=params.units.pres_cgs / params.units.time_cgs
    Threads.@threads for i in eachindex(rho)
        r=Float64(rho[i]); pr=Float64(press[i]); bsq=Float64(b1[i])^2+Float64(b2[i])^2+Float64(b3[i])^2
        isfinite(r) && r>0 && isfinite(pr) && pr>0 && isfinite(bsq) || error("Invalid primitive cell $i")
        n=r*params.units.n_cgs; t=pr/r*params.units.temp_cgs
        fields[1][i]=n; fields[2][i]=t; fields[3][i]=bsq==0 ? Inf32 : 2pr/bsq
        fields[4][i]=NE_NH_PER_NTOT2*n*n*interp_emissivity(table,t,"gamma_total";clamp_below)
        qohm=Float64(ohm[i]); qvisc=Float64(visc[i])
        isfinite(qohm) && qohm>=0 && isfinite(qvisc) && qvisc>=0 || error("Invalid saved irreversible heating at cell $i")
        fields[5][i]=qohm*rate_cgs; fields[6][i]=qvisc*rate_cgs
    end
    return fields
end
# Explicit sentinels: zero emission/heating transparent; beta=Inf high-end saturated.
log_sample(v)=v==0 ? -99f0 : isinf(v) ? 99f0 : Float32(log10(v))
function coarse_piece(fields, own, factor)
    dims=Tuple(own .÷ factor); coarse=[zeros(Float32,dims) for _ in fields]
    Threads.@threads for k in 1:dims[3]
        for j in 1:dims[2], i in 1:dims[1], q in eachindex(fields)
            s=0.0
            for c in 1:factor[3], b in 1:factor[2], a in 1:factor[1]
                s+=fields[q][(i-1)*factor[1]+a,(j-1)*factor[2]+b,(k-1)*factor[3]+c]
            end
            coarse[q][i,j,k]=s/prod(factor)
        end
    end
    coarse
end
extent_text(lo,hi)=join([v for d in 1:3 for v in (lo[d],hi[d])]," ")
function write_vti(path,fields,lo,hi,p)
    origin=p["origin_kpc"].+0.5.*p["spacing_kpc"]
    atomic_write(path) do io
        println(io,"<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">")
        ext=extent_text(lo,hi)
        println(io,"<ImageData WholeExtent=\"$ext\" Origin=\"$(join(origin," "))\" Spacing=\"$(join(p["spacing_kpc"]," "))\"><Piece Extent=\"$ext\"><PointData>")
        offset=0
        for (name,a) in zip(VOLUME_FIELDS,fields)
            println(io,"<DataArray type=\"Float32\" Name=\"log_$(name)\" format=\"appended\" offset=\"$offset\"/>")
            offset+=8+4length(a)
        end
        println(io,"</PointData><CellData/></Piece></ImageData><AppendedData encoding=\"raw\">")
        write(io,'_')
        for a in fields
            write(io,htol(UInt64(4length(a))))
            write(io,htol.(reinterpret(UInt32,vec(log_sample.(a)))))
        end
        print(io,"\n</AppendedData></VTKFile>\n")
    end
end
function valid_piece(out,i,p)
    stem=joinpath(out,piece_name(i)); marker=stem*".toml"
    isfile(marker) || return false
    m=TOML.parsefile(marker); get(m,"id","")==p["id"] || return false
    required = get(p,"export_web",true) ? [(".vti","vti_sha256"),(".h5","coarse_sha256")] : [(".vti","vti_sha256")]
    all(isfile(stem*ext) && file_sha(stem*ext)==get(m,key,"") for (ext,key) in required)
end
function export_pieces(out;rank=0,workers=1)
    p=TOML.parsefile(joinpath(out,"plan.toml")); validate_plan(p)
    0<=rank<workers || error("Bad worker rank/count")
    g=volume_grid(p["snapshot"]); params=SimulationParameters(p["input"])
    cfg=load_emission_config(); tab=load_emission_tables(cfg).halpha
    h5open(p["snapshot"],"r") do f
        for (i,piece) in enumerate(pieces(p))
            (i-1)%workers==rank || continue
            valid_piece(out,i,p) && continue
            raw=read_region(f,g,piece.lo,piece.point_hi)
            fields=derive_volume(raw,params,tab;clamp_below=cfg["tables"]["clamp_below_T_min"])
            own=piece.hi.-piece.lo.+1
            stem=joinpath(out,piece_name(i)); cp=stem*".h5"
            if get(p,"export_web",true)
                coarse=coarse_piece(fields,own,p["web_factor"])
                temp=cp*".tmp."*string(getpid())
                h5open(temp,"w") do hf
                    for (name,a) in zip(VOLUME_FIELDS,coarse); hf[name]=a; end
                end
                mv(temp,cp;force=true)
            end
            write_vti(stem*".vti",fields,piece.lo,piece.point_hi,p)
            stats=Dict{String,Any}(); region=Tuple(1:n for n in own)
            for (name,a) in zip(VOLUME_FIELDS,fields)
                av=@view a[region...]; vals=filter(v->isfinite(v)&&v>0,av)
                stats[name]=Dict("positive_min"=>isempty(vals) ? 0.0 : minimum(vals),
                    "positive_max"=>isempty(vals) ? 0.0 : maximum(vals),
                    "zero"=>count(==(0),av),"infinite"=>count(isinf,av))
            end
            stats["temperature"]["below_table_floor"]=count(<(first(tab.T_K)),@view fields[2][region...])
            write_toml(stem*".toml",Dict("id"=>p["id"],"vti_sha256"=>file_sha(stem*".vti"),
                "coarse_sha256"=>(get(p,"export_web",true) ? file_sha(cp) : ""), "statistics"=>stats))
            println("worker $rank/$workers: piece $i/$(length(pieces(p))) complete"); flush(stdout)
            raw=nothing; fields=nothing; coarse=nothing; GC.gc()
        end
    end
end
function finalize_volume(out)
    p=TOML.parsefile(joinpath(out,"plan.toml")); validate_plan(p); ps=pieces(p)
    all(valid_piece(out,i,p) for i in eachindex(ps)) || error("Missing/stale/corrupt piece; rerun pieces stage")
    atomic_write(joinpath(out,"volume.pvti")) do io
        origin=p["origin_kpc"].+0.5.*p["spacing_kpc"]
        println(io,"<?xml version=\"1.0\"?><VTKFile type=\"PImageData\" version=\"1.0\" byte_order=\"LittleEndian\">")
        println(io,"<PImageData WholeExtent=\"$(extent_text([0,0,0],p["grid"].-1))\" GhostLevel=\"0\" Origin=\"$(join(origin," "))\" Spacing=\"$(join(p["spacing_kpc"]," "))\"><PPointData>")
        for name in VOLUME_FIELDS; println(io,"<PDataArray type=\"Float32\" Name=\"log_$name\"/>"); end
        println(io,"</PPointData><PCellData/>")
        for (i,s) in enumerate(ps)
            println(io,"<Piece Extent=\"$(extent_text(s.lo,s.point_hi))\" Source=\"$(piece_name(i)).vti\"/>")
        end
        println(io,"</PImageData></VTKFile>")
    end
    export_web=get(p,"export_web",true)
    web=joinpath(out,"web")
    export_web && mkpath(web)
    for name in (export_web ? VOLUME_FIELDS : String[])
        a=zeros(Float32,ntuple(_->p["web_size"],3)) # 8 MiB at 128³
        for (i,s) in enumerate(ps)
            start=s.lo.÷p["web_factor"].+1
            part=h5open(f->read(f,name),joinpath(out,piece_name(i)*".h5"),"r")
            rr=Tuple(start[d]:(start[d]+size(part,d)-1) for d in 1:3); a[rr...]=part
        end
        atomic_write(joinpath(web,name*".f32")) do io
            write(io,htol.(reinterpret(UInt32,vec(log_sample.(a)))))
        end
    end
    stats=Dict{String,Any}()
    for name in VOLUME_FIELDS
        records=[TOML.parsefile(joinpath(out,piece_name(i)*".toml"))["statistics"][name] for i in eachindex(ps)]
        positives=filter(>(0),[r["positive_min"] for r in records])
        stats[name]=Dict("positive_min"=>isempty(positives) ? 0.0 : minimum(positives),
            "positive_max"=>maximum(r["positive_max"] for r in records),
            "zero"=>sum(r["zero"] for r in records),"infinite"=>sum(r["infinite"] for r in records))
        name=="temperature" && (stats[name]["below_table_floor"]=sum(r["below_table_floor"] for r in records))
    end
    meta=Dict(k=>p[k] for k in ["id","run","grid","time_code","time_eddy","origin_kpc","spacing_kpc","config_hash","halpha_table_sha256","units"])
    merge!(meta,Dict("snapshot"=>basename(p["snapshot"]),"schema"=>2,"web_size"=>p["web_size"],
        "web_factor"=>p["web_factor"],"statistics"=>stats,"fields"=>VOLUME_FIELDS,
        "representation"=>"Native cell-centre samples; trilinear interpolation of log10 fields. Outer half-cell on each box face is not rendered by VTK.",
        "web_representation"=>"Volume-weighted means of LINEAR derived fields, then log10; Float32, x1 fastest, little endian. No quantitative use below coarse-cell scale.",
        "halpha"=>"Intrinsic volumetric emissivity, erg cm^-3 s^-1; schure_fi, gamma_total, n_e n_H normalization. Coefficient clamped below 1e4 K; no radiative transfer, extinction or observational PSF.",
        "heating"=>"Saved in-situ ohmic_heating and viscous_heating multiplied by units.pres_cgs / units.time_cgs, in erg cm^-3 s^-1. Irreversible volumetric rates, not per-particle heating, external thermostat, or reconstructed derivatives. Zero rates are transparent; no negative rates are clipped.",
        "identity_method"=>"Raw snapshot path/size/mtime/metadata, not full raw-file checksum. Derived pieces and model inputs use SHA256.",
        "export_web"=>export_web,
        "web_sha256"=>Dict(name=>file_sha(joinpath(web,name*".f32")) for name in (export_web ? VOLUME_FIELDS : String[]))))
    write_json(joinpath(out,"manifest.json"),meta)
    if export_web
        write_json(joinpath(web,"manifest.json"),meta)
        for name in ["index.html","viewer.js"]
            cp(joinpath(@__DIR__,"web",name),joinpath(web,name);force=true)
        end
        cp(joinpath(@__DIR__,"style.json"),joinpath(web,"style.json");force=true)
    end
    println("Finalized $(joinpath(out,"volume.pvti")); browser export: $export_web")
end
function volume_main(args=ARGS)
    opts=Dict("run"=>"2048_eta3e-4","stage"=>"all","piece-edge"=>"128","web-size"=>"128"); i=1
    while i<=length(args)
        a=args[i]
        if a in ["-h","--help"]
            println("julia --project=. -t N paraview_export.jl [RUN] --out DIR [--snapshot FILE] [--stream out2] [--input DECK] [--piece-edge 128] [--web-size 128] [--no-web] [--stage plan|pieces|finalize|all] [--rank 0 --workers 1]"); return
        elseif a=="--no-web"
            opts["no-web"]="true"
        elseif startswith(a,"--")
            k=a[3:end]; k in ["run","stage","piece-edge","web-size","out","snapshot","input","rank","workers","stream"] || error("Unknown option $a")
            i+=1; i<=length(args) || error("Missing value for $a"); opts[k]=args[i]
        else
            opts["run"]=a
        end
        i+=1
    end
    haskey(opts,"out") || error("--out is required; derived products must have an explicit destination")
    stage=opts["stage"]; stage in ["all","plan","pieces","finalize"] || error("Invalid stage")
    out=abspath(opts["out"])
    if stage in ["all","plan"]
        existing=isfile(joinpath(out,"plan.toml")) ? TOML.parsefile(joinpath(out,"plan.toml")) : Dict()
        # Requeue resumes the originally selected latest snapshot, even when
        # another output arrives in the source directory in the meantime.
        volume_plan(opts["run"];stream=get(opts,"stream",nothing),snapshot=get(opts,"snapshot",get(existing,"snapshot",nothing)),input=get(opts,"input",get(existing,"input",nothing)),out,
            edge=parse(Int,opts["piece-edge"]),web_size=parse(Int,opts["web-size"]),export_web=!haskey(opts,"no-web"))
    end
    if stage in ["all","pieces"]
        rank=parse(Int,get(opts,"rank",get(ENV,"PMI_RANK",get(ENV,"OMPI_COMM_WORLD_RANK","0"))))
        workers=parse(Int,get(opts,"workers",get(ENV,"PMI_SIZE",get(ENV,"OMPI_COMM_WORLD_SIZE","1"))))
        haskey(ENV,"SLURM_NTASKS") && parse(Int,ENV["SLURM_NTASKS"])>1 && stage=="pieces" && workers==1 && error("MPI rank environment missing; refusing duplicate writes")
        stage=="all" && workers>1 && error("Use plan → parallel pieces → finalize for a multi-process export")
        export_pieces(out;rank,workers)
    end
    stage in ["all","finalize"] && finalize_volume(out)
end
