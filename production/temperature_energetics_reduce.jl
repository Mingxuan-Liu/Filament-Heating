# Saved-state temperature energetics. No simulation or solver reconstruction is run.
using HDF5, SHA, Printf, Dates, TOML
include(joinpath(@__DIR__, "runs.jl"))
isdefined(@__MODULE__, :TemperatureEnergetics) || include(joinpath(@__DIR__, "temperature_energetics_core.jl"))

const TE_CACHE_SCHEMA = 1
const TE_RUNS = ("128_eta5e-3", "256_eta5e-3_kappa0")
const TE_REQUIRED = ("rho", "press", "ohmic_heating", "viscous_heating")
const TE_SOURCE_FILES = ("production/temperature_energetics_reduce.jl", "production/temperature_energetics_core.jl",
    "production/temperature_energetics_parallel.jl",
    "parameters.jl", "file_reader.jl", "field_deriver.jl", "production/runs.jl")
te_sha(path) = open(io -> bytes2hex(sha256(io)), path)
te_code_hash() = bytes2hex(sha256(join((te_sha(joinpath(REPO_ROOT,p)) for p in TE_SOURCE_FILES), "\n")))

"""Select by chronology in the late-time window (SAT_T_EDDY = 2).
This is deliberately later than production_snapshots' profile interval starting at 1.
An explicit list is still required to be inside the documented late interval.
"""
function temperature_energetics_snapshots(run; snapshots=nothing,allow_other_run=false)
    run in TE_RUNS || allow_other_run || error("This preliminary assignment authorizes only $(TE_RUNS); future runs need explicit --allow-production-run")
    params=run_params(run);dir=resolve_job_dir(run)
    # Explicit snapshots never hydrate unrelated cloud files. For the two known
    # fresh runs, reverse output order until the late-time boundary is bracketed.
    # Future arbitrary restart campaigns use full metadata chronology instead.
    ss = if snapshots!==nothing || run in TE_RUNS
        files=filter(f->startswith(f,run*".out2.")&&endswith(f,".athdf"),readdir(dir))
        sort!(files;rev=true);found=NamedTuple[];previous=Inf
        for f in files
            idx=parse(Int,match(r"\.(\d+)\.athdf$",f).captures[1])
            snapshots===nothing || idx in snapshots || continue
            t=h5open(joinpath(dir,f),"r") do h;Float64(read_attribute(h,"Time"));end
            t<=previous || error("Nonmonotonic snapshot numbering; explicit selection required")
            previous=t;eddy=t/eddy_turnover_time(params)
            if snapshots===nothing && eddy<SAT_T_EDDY;break;end
            push!(found,(file=f,index=idx,t_code=t,t_eddy=eddy))
        end
        sort!(found;by=s->s.t_code)
    else
        probe_snapshots(dir,params)
    end
    late=filter(s->s.t_eddy>=SAT_T_EDDY,ss)
    isempty(late) && error("No snapshots in the established late-time window t/t_eddy >= $SAT_T_EDDY")
    snapshots===nothing && return select_snapshots(late,first(late).t_eddy,last(late).t_eddy;n=4,method=:linear)
    chosen=filter(s->s.index in snapshots,late)
    Set(s.index for s in chosen)==Set(snapshots) || error("Requested snapshot missing or outside late-time window")
    chosen
end

te_cache_path(run,index) = joinpath(CACHE_DIR,run,"temperature_energetics",lpad(index,5,'0')*".h5")
selected_temperature_energetics_paths(run; snapshots=nothing) =
    [te_cache_path(run,s.index) for s in temperature_energetics_snapshots(run;snapshots)]

"""Instantaneous pure radiation and actually applied thermostat at the saved state.
The per-run table already incorporates its low-temperature ionization prescription.
Activation follows the maintained pgen's strict time > start_cooling_time condition.
"""
function te_source_rates(T,rho,params,table,hp,time_code,start_code)
    C=similar(T,Float64);G=similar(T,Float64)
    te_source_rates!(C,G,T,rho,params,table,hp,time_code,start_code)
end

function te_source_rates!(C,G,T,rho,params,table,hp,time_code,start_code)
    active=time_code>start_code
    tt=table["T"]::Vector{Float64};ll=table["Lambda"]::Vector{Float64}
    amp=hp.dedt_heat_cgs*HEATING_APPLIED_FACTOR
    @inbounds for i in eachindex(T,rho)
        C[i]=active ? cooling_rate_cgs(rho[i]/(MU*AMU),interp_cool_table(tt,ll,T[i])) : 0.0
        G[i]=active ? amp*heating_taper(T[i]/params.temp0_cgs,hp) : 0.0
    end
    C,G
end

include(joinpath(@__DIR__,"temperature_energetics_parallel.jl"))

function te_write_tree(g,d)
    for (k,v) in d
        if v isa AbstractDict
            child=create_group(g,String(k));te_write_tree(child,v);close(child)
        elseif v isa Bool
            g[String(k)]=Int(v)
        elseif v isa Tuple
            g[String(k)]=collect(v)
        else
            g[String(k)]=v
        end
    end
end
function te_read_tree(g)
    Dict{String,Any}(String(k)=>(g[k] isa HDF5.Group ? te_read_tree(g[k]) : read(g,k)) for k in keys(g))
end
function load_temperature_energetics(path; validate_sources=false)
    d=h5open(te_read_tree,path,"r")
    d["metadata"]["schema"]==TE_CACHE_SCHEMA || error("Stale temperature energetics schema")
    d["metadata"]["code_sha256"]==te_code_hash() || error("Stale temperature energetics source hash: $path. Rerun reduction.")
    if validate_sources
        for (_,s) in d["metadata"]["sources"]
            isfile(s["path"]) || error("Missing cached input $(s["path"])")
            te_sha(s["path"])==s["sha256"] || error("Changed cached input $(s["path"])")
        end
    end
    d
end

function te_preflight(source,params;allow_other_run=false)
    grid=athdf_grid(source)
    (maximum(grid.nx)<=256 || allow_other_run) || error("This assignment does not authorize higher-resolution data")
    grid.root_grid_size==(params.nx1,params.nx2,params.nx3) || error("Run deck/root grid mismatch")
    h5open(source,"r") do f
        String(read_attribute(f,"Coordinates"))=="cartesian" || error("Only Cartesian cell volumes implemented")
        mb=Tuple(Int.(read_attribute(f,"MeshBlockSize")));loc=Int.(read(f,"LogicalLocations"))
        all(grid.nx .% mb .== 0) || error("MeshBlock tiling incomplete")
        nb=grid.nx .÷ mb
        size(loc)==(3,prod(nb)) || error("Incorrect number of active MeshBlocks")
        expected=Set((i,j,k) for i=0:nb[1]-1 for j=0:nb[2]-1 for k=0:nb[3]-1)
        Set(Tuple(loc[:,b]) for b in axes(loc,2))==expected || error("Overlapping/missing MeshBlocks")
        names=String.(read_attribute(f,"VariableNames"))
        all(k->k in names,TE_REQUIRED) || error("Missing saved required heating field; no derivative substitution allowed")
        for dim=1:3
            faces=Float64.(read(f,"x$(dim)f"))
            size(faces)==(mb[dim]+1,prod(nb)) || error("Faces include ghosts or have wrong shape")
            all(>(0),diff(faces;dims=1)) || error("Nonpositive cell widths")
            # Check each coordinate interval at each logical location, including
            # nonuniform cells, so duplicate/covered physical zones cannot enter.
            coordblocks=Dict{Int,Vector{Float64}}()
            for b in axes(loc,2)
                idx=loc[dim,b];v=faces[:,b]
                if haskey(coordblocks,idx)
                    v==coordblocks[idx] || error("Inconsistent face coordinates")
                else
                    coordblocks[idx]=v
                end
            end
            for idx=0:nb[dim]-2
                last(coordblocks[idx])==first(coordblocks[idx+1]) || error("Noncontiguous blocks")
            end
            lo=getproperty(params,Symbol("x$(dim)min"));hi=getproperty(params,Symbol("x$(dim)max"))
            isapprox(first(coordblocks[0]),lo;rtol=2eps(Float32),atol=2eps(Float32)) &&
                isapprox(last(coordblocks[nb[dim]-1]),hi;rtol=2eps(Float32),atol=2eps(Float32)) || error("Domain boundary mismatch")
        end
    end
    grid
end

function te_peaks!(r)
    centers=10.0.^((r["edges"][1:end-1].+r["edges"][2:end])./2)
    p,s=_pdf_peaks(centers,r["derived"]["p_V"])
    r["peaks"]=Dict("indices"=>p,"pdf_smoothed_for_detection_only"=>s,
        "status"=>length(p)>=2 ? "outermost significant volume-PDF modes" : "no distinct cold/hot pair",
        "cold_index"=>length(p)>=2 ? first(p) : 0,"hot_index"=>length(p)>=2 ? last(p) : 0,
        "definition"=>"field_deriver._pdf_peaks: 3-bin mean; >=1% of tallest, 0.7 dex separation; outermost modes. Budgets are never smoothed.")
    r
end

function te_history_validation(run,snap,r,params,hp)
    hist=read_hst(resolve_job_dir(run));j=argmin(abs.(hist.time .- snap.t_code))
    dt=abs(hist.time[j]-snap.t_code)
    out=Dict{String,Any}("time_difference_code"=>dt,"history_time"=>hist.time[j],
        "definition"=>"History mass and saved-stencil dissipation; Q/Einj columns times dedt. No Edot cool comparison because it is a finite-source-step net update.",
        "tolerance"=>6e-6,"status"=>"skipped: no matching printed time")
    # The hst contains six significant decimal digits; require the same time to its print precision.
    dt <= 5e-6*max(abs(snap.t_code),1.0) || return out
    units=params.units;pf=units.pres_cgs*units.length_cgs^3/units.time_cgs
    refs=Dict("mass"=>r["whole"]["M"]/(units.rho_cgs*units.length_cgs^3))
    vals=Dict("mass"=>Float64(hist[j,"mass"]))
    for (scope,col,channel) in (("whole","Qohm/Einj","Q_eta"),("whole","Qvis/Einj","Q_nu"),
                               ("window","Qohm/Einj Ha","Q_eta"),("window","Qvis/Einj Ha","Q_nu"))
        col in names(hist) || continue
        refs[scope*"_"*channel]=r[scope][channel]/pf/hp.dedt
        vals[scope*"_"*channel]=Float64(hist[j,col])
    end
    residuals=Dict(k=>abs(v-vals[k])/max(abs(v),abs(vals[k]),floatmin(Float64)) for (k,v) in refs)
    out["measured"]=refs;out["history"]=vals;out["relative_residuals"]=residuals
    out["status"]=all(isfinite(v)&&v<=out["tolerance"] for v in values(residuals)) ? "pass" : "fail"
    out
end

function te_write_tables(path,data)
    for binning in ("primary","double","shifted")
        r=data[binning];b=r["bins"];d=r["derived"];edges=r["edges"]
        cols=vcat(["count","V","M","Q_eta","Q_nu","Q_tot","L","G"],sort!(collect(keys(d))))
        open(replace(path,".h5"=>"_$(binning).tsv"),"w") do io
            println(io,"# Additive units: V cm^3, M g, Q/L/G erg/s; P erg/s/dex, s erg/g/s; x=log10(T/T0)")
            println(io,join(vcat(["x_left","x_right","T_left_K","T_right_K"],cols),'\t'))
            for i in eachindex(b["count"])
                row=Any[edges[i],edges[i+1],r["temperature_edges_K"][i],r["temperature_edges_K"][i+1]]
                append!(row,[haskey(b,k) ? b[k][i] : d[k][i] for k in cols])
                println(io,join(row,'\t'))
            end
        end
    end
end

function reduce_temperature_energetics_snapshot(run,snap;force=false,batch_blocks=8,
                                               workers=Threads.nthreads(),allow_other_run=false)
    batch_blocks>0 || error("Batch blocks must be positive")
    1<=workers<=Threads.nthreads() || error("Workers must be between 1 and Julia's thread count")
    dir=resolve_job_dir(run);source=joinpath(dir,snap.file);params=run_params(run)
    grid=te_preflight(source,params;allow_other_run);path=te_cache_path(run,snap.index)
    if !force && isfile(path)
        load_temperature_energetics(path;validate_sources=true)
        return path
    end
    table=cool_table_for(run);hp=heat_params(run);raw=read_athinput(athinput_path(run))
    start=Float64(get(get(raw,"cooling",Dict()),"start_cooling_time",0.0))
    isfinite(hp.dedt_heat_cgs)&&hp.dedt_heat_cgs>=0 || error("Invalid imposed heating amplitude")
    edges=collect(range(-3.0,2.0;length=129));dx=5/128
    ac=Dict(k=>TemperatureEnergetics.init_accumulator(;edges=e,T0=params.temp0_cgs) for (k,e) in
        (("primary",edges),("double",collect(range(-3.0,2.0;length=257))),("shifted",edges.+dx/2)))
    independent=Dict(k=>0.0 for k in ("V","M","Q_eta","Q_nu","Q_tot","L","G"))
    loT=Inf;hiT=-Inf;cellcount=0
    performance=Dict{String,Any}("workers_requested"=>workers,"hdf5_read_seconds"=>0.0,
        "compute_seconds"=>0.0,"merge_seconds"=>0.0,
        "parallelism"=>"Worker-local compensated additive sums; serial HDF5/hash/render; fixed-order merge")
    h5open(source,"r") do f
        mb=Tuple(Int.(read_attribute(f,"MeshBlockSize")));nb=Int(read_attribute(f,"NumMeshBlocks"))
        vn=String.(read_attribute(f,"VariableNames"));lookup=Dict{String,Tuple{String,Int}}();off=0
        for (ds,nv) in zip(read_attribute(f,"DatasetNames"),read_attribute(f,"NumVariables"))
            size(f[String(ds)])==(mb...,nb,Int(nv)) || error("Dataset shape includes ghosts or is malformed")
            for v=1:nv;lookup[vn[off+v]]=(String(ds),v);end;off+=nv
        end
        widths=[diff(Float64.(read(f,"x$(d)f"));dims=1) for d=1:3]
        batch_cells=prod(mb)*min(batch_blocks,nb)
        reserved=8.0*2^30+32.0batch_cells+nb*(512.0+32sum(mb .+ 1))
        pool=te_worker_pool((edges,collect(range(-3.0,2.0;length=257)),edges.+dx/2),
                            params.temp0_cgs,batch_cells;workers,reserved)
        performance["workers_used"]=length(pool)
        performance["batch_blocks"]=batch_blocks
        performance["resident_batch_cells"]=batch_cells
        for first=1:batch_blocks:nb
            last=min(first+batch_blocks-1,nb)
            t=time_ns()
            # HDF5 stays on this thread. Raw arrays are read-only during compute.
            field=map(TE_REQUIRED) do k
                ds,v=lookup[k];f[ds][:,:,:,first:last,v]
            end
            performance["hdf5_read_seconds"]+=(time_ns()-t)/1e9
            t=time_ns()
            te_compute_batch!(pool,field,widths,mb,first,params,table,hp,snap.t_code,start)
            performance["compute_seconds"]+=(time_ns()-t)/1e9
        end
        t=time_ns()
        independent=te_merge_workers!(ac,pool)
        loT=minimum(w.min_temperature for w in pool);hiT=maximum(w.max_temperature for w in pool)
        cellcount=sum(w.cell_count for w in pool)
        performance["observed_thread_ids"]=sort!(collect(union((w.thread_ids for w in pool)...)))
        performance["merge_seconds"]=(time_ns()-t)/1e9
    end
    data=Dict{String,Any}(k=>te_peaks!(TemperatureEnergetics.finalize_accumulator(a)) for (k,a) in ac)
    res=Dict(k=>abs(v-data["primary"]["whole"][k])/max(abs(v),floatmin(Float64)) for (k,v) in independent)
    maximum(values(res))<=2e-10 || error("Independent additive sums fail: $res")
    domain=(params.Lx1*params.Lx2*params.Lx3)*params.units.length_cgs^3
    volres=abs(independent["V"]-domain)/domain
    volres<=2e-6 || error("Cell volume does not fill physical domain")
    cellcount==prod(grid.nx) || error("Active-cell count mismatch")
    data["validation"]=Dict("independent_totals"=>independent,"independent_relative_residuals"=>res,
        "sum_tolerance"=>2e-10,"domain_volume_relative_residual"=>volres,"history"=>te_history_validation(run,snap,data["primary"],params,hp))
    data["validation"]["history"]["status"]=="fail" && error("History/snapshot consistency failed: $(data["validation"]["history"])")
    sources=Dict("snapshot"=>source,"athinput"=>athinput_path(run),"cooling_table"=>find_cool_table(dir),
        "maintained_pgen_reference_only"=>joinpath(REPO_ROOT,"setups","resistive_TI.cpp"),
        "normalization_audit_reference_only"=>joinpath(REPO_ROOT,"reports","heating_normalization_audit_2026-09-22.md"),
        "run_diagnostic_provenance"=>joinpath(REPO_ROOT,"reports","magnetic_work_2026-10-09.md"))
    hfiles=filter(f->endswith(f,".hst"),readdir(dir));length(hfiles)==1 && (sources["history"]=joinpath(dir,only(hfiles)))
    hash_start=time_ns()
    source_records=Dict(k=>Dict("path"=>v,"sha256"=>te_sha(v),"bytes"=>filesize(v)) for (k,v) in sources)
    performance["source_hash_seconds"]=(time_ns()-hash_start)/1e9
    metadata=Dict{String,Any}("schema"=>TE_CACHE_SCHEMA,"run"=>run,"snapshot"=>snap.index,"time"=>snap.t_code,
        "time_eddy"=>snap.t_eddy,"time_cgs"=>snap.t_code*params.units.time_cgs,"T0_K"=>params.temp0_cgs,
        "grid"=>collect(grid.nx),"cell_count"=>cellcount,"min_temperature_K"=>loT,"max_temperature_K"=>hiT,
        "late_start_eddy"=>SAT_T_EDDY,"selection"=>"Four evenly spaced chronological available snapshots at t/t_eddy >= 2; last is primary. Explicit overrides recorded by returned index list.",
        "late_time_eligible"=>snap.t_eddy>=SAT_T_EDDY,"bin_definition"=>"Current Figure 7 production/reduce.jl:128 bins from log10(T/T0)=-3 to 2; half-open except inclusive final edge; shifted +0.5 primary dex width",
        "cooling_definition"=>"Pure instantaneous n_e n_H Lambda(T); own run's table; clamped log-log interpolant; no second ionization correction; saved cooling field unused",
        "heating_definition"=>"Nominal run amplitude times parameters.jl HEATING_APPLIED_FACTOR times heating_taper; separate from explicit dissipation",
        "source_start_code"=>start,"source_active"=>snap.t_code>start,"nominal_heating_cgs"=>hp.dedt_heat_cgs,
        "applied_heating_cgs"=>hp.dedt_heat_cgs*HEATING_APPLIED_FACTOR,"heating_factor"=>HEATING_APPLIED_FACTOR,
        "heat_tcut_frac"=>hp.tcut_frac,"heat_tcut_width"=>hp.tcut_width,"eta_code"=>Float64(raw["eta_ohm"]),
        "nu_code"=>Float64(raw["nu_iso"]),"kappa_code"=>Float64(raw["kappa_iso"]),"dedt_code"=>hp.dedt,
        "unit_length_cgs"=>params.units.length_cgs,"unit_rho_cgs"=>params.units.rho_cgs,
        "unit_pressure_cgs"=>params.units.pres_cgs,"unit_time_cgs"=>params.units.time_cgs,
        "source_provenance_limit"=>"Maintained-source diagnostic definitions and adopted heating correction; no per-run executable hash. 128 runtime log supports units/taper; 256 lacks runtime/build log. Correction source audit is not executable verification.",
        "existing_provenance"=>"reports/magnetic_work_2026-10-09.md; reports/heating_normalization_audit_2026-09-22.md; REPORT.md A1/A2 concern another historical run and missing inventory, not these run identities",
        "code_sha256"=>te_code_hash(),"created_utc"=>string(now(UTC)),"performance"=>performance,
        "sources"=>source_records)
    data["metadata"]=metadata
    mkpath(dirname(path));tmp=path*".tmp"
    h5open(tmp,"w") do f;te_write_tree(f,data);end
    mv(tmp,path;force=true);te_write_tables(path,data)
    @info "Temperature energetics cache" run snapshot=snap.index time=snap.t_code cells=cellcount path
    path
end

function reduce_temperature_energetics(run;force=false,snapshots=nothing,allow_other_run=false)
    paths=[reduce_temperature_energetics_snapshot(run,s;force,allow_other_run) for s in temperature_energetics_snapshots(run;snapshots,allow_other_run)]
    manifest=Dict("run"=>run,"code_sha256"=>te_code_hash(),"schema"=>TE_CACHE_SCHEMA,
        "paths"=>basename.(paths),"selection_rule"=>"Four chronological late-time snapshots by default; explicit selections replace this campaign manifest",
        "indices"=>[load_temperature_energetics(p)["metadata"]["snapshot"] for p in paths])
    output=joinpath(dirname(first(paths)),"selection.toml")
    open(output*".tmp","w") do io;TOML.print(io,manifest);end
    mv(output*".tmp",output;force=true)
    paths
end

"""Load only the last completed campaign selection, without opening raw inputs."""
function energetics_cache_paths(run;snapshot=nothing,allow_other_run=false)
    run in TE_RUNS || allow_other_run || error("Unauthorized preliminary run")
    manifest=joinpath(CACHE_DIR,run,"temperature_energetics","selection.toml")
    isfile(manifest) || error("No completed temperature energetics selection for $run")
    m=TOML.parsefile(manifest)
    m["schema"]==TE_CACHE_SCHEMA && m["code_sha256"]==te_code_hash() && m["run"]==run || error("Stale selection manifest; rerun reduction")
    paths=[joinpath(dirname(manifest),p) for p in m["paths"]]
    out=String[]
    for p in paths
        d=load_temperature_energetics(p)
        d["metadata"]["run"]==run || error("Mixed-run cache selection")
        if snapshot===nothing || d["metadata"]["snapshot"]==snapshot;push!(out,p);end
    end
    isempty(out) && error("Requested snapshot is not in the latest completed campaign")
    sort!(out;by=p->load_temperature_energetics(p)["metadata"]["time"])
end
