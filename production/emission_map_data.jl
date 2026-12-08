# Stream the native x1-x2 emissivity slice and x3 intensity projections.
# julia --project=. production/emission_map_data.jl RUN OUTPUT.h5 [OUT2_INDEX] [--slice-only --expect-grid=N --expect-time=T --reuse]
using HDF5, SHA
isdefined(@__MODULE__, :emissivity) || include(joinpath(@__DIR__, "..", "emissivity.jl"))

const EMISSION_MAP_SOLID_ANGLE = (π / (180 * 3600))^2  # sr per square arcsecond
_emap_sha(path) = bytes2hex(open(sha256, path))

emission_map_grid(f, path, p) = native_uniform_grid(f, path, p, ("rho", "press"))

function emission_slice_geometry(p, nx)
    lower = (p.x1min, p.x2min, p.x3min)
    upper = (p.x1max, p.x2max, p.x3max)
    spacing = (upper .- lower) ./ nx
    mid = cld(nx[3], 2)  # Lower central cell on an even grid.
    kpc = p.units.length_kpc
    center(d,i) = (lower[d] + (i-0.5)*spacing[d])*kpc
    return (; x_kpc=[center(1,i) for i in 1:nx[1]], y_kpc=[center(2,i) for i in 1:nx[2]],
            slice_index=mid, slice_coordinate_kpc=center(3,mid), spacing_kpc=spacing .* kpc)
end

"""Read only the rho and press hyperslabs that intersect the native emissivity plane."""
function native_emission_slice(path, p, tables; clamp_below=true)
    return h5open(path, "r") do f
        g = emission_map_grid(f, path, p)
        plane = emission_slice_geometry(p, g.nx)
        block_row, local_k = divrem(plane.slice_index - 1, g.mb[3])
        slices = (halpha=fill(NaN, g.nx[1:2]), xray=fill(NaN, g.nx[1:2]))
        rho_ds, rho_var = g.fields["rho"]
        press_ds, press_var = g.fields["press"]
        rho_data, press_data = f[rho_ds], f[press_ds]
        try
            for b in axes(g.loc, 2)
                g.loc[3,b] == block_row || continue
                rho = rho_data[:,:,local_k+1,b,rho_var]
                press = press_data[:,:,local_k+1,b,press_var]
                all(v -> isfinite(v) && v > 0, rho) && all(v -> isfinite(v) && v > 0, press) ||
                    error("Invalid density or pressure on the midplane in block $b")
                i0, j0 = g.loc[1,b]*g.mb[1], g.loc[2,b]*g.mb[2]
                xy = (i0+1:i0+g.mb[1], j0+1:j0+g.mb[2])
                for (field, tab, column) in ((slices.halpha, tables.halpha, "gamma_total"),
                                             (slices.xray, tables.xray, "Lambda_band"))
                    view(field, xy...) .= emissivity(rho, press, tab, p; column, clamp_below)
                end
            end
        finally
            close(rho_data)
            close(press_data)
        end
        all(field -> all(v -> isfinite(v) && v >= 0, field), slices) ||
            error("Invalid or incomplete native emissivity plane")
        return (; slices, nx=g.nx, level=g.level, plane...)
    end
end

function emission_block_summary(rho, press, tab, p, column, clamp_below, mid_index, block)
    e = emissivity(rho, press, tab, p; column, clamp_below)
    all(x -> isfinite(x) && x >= 0, e) || error("Invalid $column emissivity in block $block")
    # Copy the plane so the result does not retain the 3-D emissivity buffer.
    slice = 1 <= mid_index <= size(e, 3) ? e[:,:,mid_index] : nothing
    return (; slice, projection=dropdims(sum(Float64, e; dims=3); dims=3), cell_sum=sum(e))
end

"""
Reduce two primitive fields, one bounded batch of meshblocks at a time. Both
outputs use linear native-cell emissivities from the same configured tables.
"""
function native_emission_maps(path, p, tables; clamp_below=true, batch_blocks=max(8, Threads.nthreads()))
    batch_blocks > 0 || throw(ArgumentError("batch_blocks must be positive"))
    h5open(path, "r") do f
        g = emission_map_grid(f, path, p)
        # Eight 64³ blocks at one thread, or one per worker through 48 threads.
        # Both primitive read slabs together are always bounded by 192 MiB.
        read_budget = clamp(Threads.nthreads(), 8, 48) * 4 * 2^20
        max_blocks = read_budget ÷ (2*sizeof(Float64)*prod(g.mb))
        max_blocks >= 1 || error("One meshblock exceeds the primitive read budget")
        batch = min(batch_blocks, max_blocks, g.nb)
        dims = g.nx[1:2]
        slices = (halpha=fill(NaN, dims), xray=fill(NaN, dims))
        projections = (halpha=zeros(dims), xray=zeros(dims))
        plane = emission_slice_geometry(p, g.nx)
        mid = plane.slice_index
        lengths_cm = g.spacing .* p.units.length_cgs
        dz_cm = lengths_cm[3]
        luminosities = zeros(2)
        data = Dict(ds => f[ds] for ds in unique(first.(collect(values(g.fields)))))
        try
            function read_batch(field, ids)
                ds, j = g.fields[field]
                return data[ds][:,:,:,ids,j]
            end
            for first_block in 1:batch:g.nb
                ids = first_block:min(first_block+batch-1,g.nb)
                rho = read_batch("rho", ids)
                press = read_batch("press", ids)
                all(x -> isfinite(x) && x > 0, rho) &&
                    all(x -> isfinite(x) && x > 0, press) || error("Invalid density or pressure in blocks $ids")
                function summarize(local_b)
                    b = ids[local_b]
                    mid_index = mid - g.loc[3,b]*g.mb[3]
                    rb, pb = view(rho,:,:,:,local_b), view(press,:,:,:,local_b)
                    return (halpha=emission_block_summary(rb, pb, tables.halpha, p, "gamma_total", clamp_below, mid_index, b),
                            xray=emission_block_summary(rb, pb, tables.xray, p, "Lambda_band", clamp_below, mid_index, b))
                end
                # Parallel work reads only in-memory slices. Neighboring blocks
                # along x3 can share one sky tile, so merge in Athena file order.
                workers = min(Threads.nthreads(), length(ids))
                summaries = workers == 1 ? map(summarize, eachindex(ids)) :
                            tmap(summarize, eachindex(ids); ntasks=workers)
                for (b, summary) in zip(ids, summaries)
                    i0, j0 = g.loc[1,b]*g.mb[1], g.loc[2,b]*g.mb[2]
                    xy = (i0+1:i0+g.mb[1], j0+1:j0+g.mb[2])
                    for (n, key) in enumerate((:halpha, :xray))
                        band = summary[key]
                        if !isnothing(band.slice)
                            view(slices[key],xy...) .= band.slice
                        end
                        view(projections[key], xy...) .+= band.projection
                        luminosities[n] += band.cell_sum * prod(lengths_cm)
                    end
                end
            end
        finally
            foreach(close, values(data))
        end
        all(all(isfinite, s) for s in slices) || error("Incomplete native midplane")
        area_cm2 = lengths_cm[1]*lengths_cm[2]
        for (n, map) in enumerate(projections)
            map .*= dz_cm * EMISSION_MAP_SOLID_ANGLE / (4π)
            inferred = sum(map) * (4π / EMISSION_MAP_SOLID_ANGLE) * area_cm2
            isapprox(inferred, luminosities[n]; rtol=2e-11) || error("Projection luminosity closure failed")
        end
        return (; slices, projections, luminosities, plane..., nx=g.nx, level=g.level,
                dz_cm, pixel_area_cm2=area_cm2, batch)
    end
end

"""Check the *loaded* emission tables against the labels used for these maps."""
function validate_emission_map_tables(cfg, tables)
    ha, xr = tables.halpha, tables.xray
    tables.prescription == "schure_fi" && get(ha.meta,"PRESCRIPTION","") == "schure_fi" ||
        error("This figure requires the schure_fi Hα table")
    cfg["tables"]["clamp_below_T_min"] && cfg["tables"]["T_min_K"] == 1e4 &&
        first(ha.T_K) == first(xr.T_K) == 1e4 || error("Expected both emission tables to clamp at 10000 K")
    band = match(r"^Lambda_X,\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*keV\b", get(xr.meta,"quantity",""))
    get(xr.meta,"PROVENANCE","") == "apec" && !isnothing(band) &&
        Tuple(parse.(Float64, band.captures)) == (cfg["xray"]["band_lo_keV"],cfg["xray"]["band_hi_keV"]) == (0.5,2.0) ||
        error("Expected an APEC table for the configured 0.5 to 2.0 keV band")
    return nothing
end

# Hash the linear, native Float64 values in Julia x1,x2 order.
_emap_plane_hash(field) = bytes2hex(sha256(reinterpret(UInt8, vec(field))))

function validate_emission_cache(output, expected, plane; slice_only)
    h5open(output, "r") do f
        for (key, value) in expected
            haskey(HDF5.attributes(f), key) && read_attribute(f, key) == value ||
                error("Stale emission cache $output (missing or different $key)")
        end
        read(f, "x_kpc") == plane.x_kpc && read(f, "y_kpc") == plane.y_kpc ||
            error("Stale map coordinates in $output")
        groups = slice_only ? ("slice",) : ("slice", "projection")
        for group in groups, band in ("halpha", "xray")
            field = read(f, "$group/$band")
            eltype(field) == Float64 && size(field) == (length(plane.x_kpc), length(plane.y_kpc)) &&
                all(v -> isfinite(v) && v >= 0, field) &&
                _emap_plane_hash(field) == read_attribute(f, "$(band)_$(group)_sha256") ||
                error("Invalid cached $group/$band in $output")
            if group == "projection"
                inferred = sum(field) * (4π / EMISSION_MAP_SOLID_ANGLE) * expected["pixel_area_cm2"]
                isapprox(inferred, read_attribute(f, band*"_luminosity_erg_s"); rtol=2e-11) ||
                    error("Cached $band projection fails luminosity closure")
            end
        end
    end
end

function write_emission_map_cache(run::AbstractString, output::AbstractString; index=nothing,
                                  slice_only=false, expected_grid=nothing, expected_time=nothing, reuse=false)
    endswith(output,".h5") || error("Expected a derived .h5 cache path")
    ispath(output) && !reuse && error("Cache already exists: $output. Select a new output path.")
    job = resolve_job_dir(run)
    deck = only(filter(f -> startswith(basename(f),"athinput") && isfile(f), readdir(job;join=true)))
    repo = dirname(@__DIR__)
    cfgpath = joinpath(repo, "emission_config.toml")
    kernel = joinpath(repo, "emissivity.jl")
    inputs = (deck, cfgpath, kernel, @__FILE__, joinpath(repo,"parameters.jl"), joinpath(repo,"file_reader.jl"))
    hashes = Dict(file => _emap_sha(file) for file in inputs)
    p = SimulationParameters(deck)
    p.raw["problem_id"] == run || error("Run identity disagrees with athinput")
    candidates = filter(readdir(job)) do name
        startswith(name,run*".out2.") && occursin(r"\.out2\.\d+\.athdf$",name) &&
            (isnothing(index) || parse(Int,split(name,'.')[end-1]) == index)
    end
    isempty(candidates) && error("No matching out2 snapshot for $run")
    times = [h5open(f -> Float64(read_attribute(f,"Time")), joinpath(job,file), "r") for file in candidates]
    all(isfinite, times) || error("Nonfinite out2 snapshot time")
    i = only(findall(==(maximum(times)), times))
    file = candidates[i]; path = abspath(joinpath(job,file)); stamp = stat(path)
    isnothing(expected_time) || times[i] == expected_time ||
        error("Expected HDF5 Time=$expected_time, found $(times[i]) in $path")
    cfg = load_emission_config(cfgpath)
    cfg.hash == hashes[cfgpath] || error("Emission config changed while loading")
    for table in (cfg["halpha"]["table_fiducial"], cfg["xray"]["table"])
        tablepath = joinpath(repo,table)
        hashes[tablepath] = _emap_sha(tablepath)
    end
    tables = load_emission_tables(cfg)
    validate_emission_map_tables(cfg,tables)
    p.units.length_cgs ≈ cfg["units"]["L_unit_cgs"] || error("Length-unit mismatch")
    grid = athdf_grid(path)
    grid.root_grid_size == (p.nx1, p.nx2, p.nx3) || error("Deck and snapshot root dimensions disagree")
    isnothing(expected_grid) || grid.nx == (expected_grid,expected_grid,expected_grid) ||
        error("Expected a native $(expected_grid)^3 grid, found $(grid.nx) in $path")
    plane = emission_slice_geometry(p, grid.nx)
    attr = Dict{String,Any}(
        "schema_version"=>(slice_only ? 2 : 1), "run"=>run, "snapshot_file"=>file, "snapshot_path"=>path,
        "snapshot_index"=>parse(Int,split(file,'.')[end-1]), "snapshot_bytes"=>stamp.size,
        "snapshot_mtime"=>stamp.mtime, "time_code"=>times[i], "time_eddy"=>times[i]/eddy_turnover_time(p),
        "nx"=>collect(grid.nx), "level"=>grid.level, "spacing_kpc"=>collect(plane.spacing_kpc),
        "slice_index_julia"=>plane.slice_index, "slice_coordinate_kpc"=>plane.slice_coordinate_kpc,
        "los"=>"x3", "array_axes_julia"=>"x1,x2", "array_axes_h5py"=>"x2,x1",
        "prescription"=>tables.prescription, "band_lo_keV"=>0.5, "band_hi_keV"=>2.0,
        "slice_units"=>"erg s^-1 cm^-3", "table_caveat"=>"Emissivity coefficients clamp below 10000 K.",
        "n_unit_cm3"=>p.units.n_cgs, "temp_unit_K"=>p.units.temp_cgs,
        "length_unit_cm"=>p.units.length_cgs, "ne_nh_per_ntot2"=>NE_NH_PER_NTOT2,
        "eta_code"=>p.eta_ohm, "nu_code"=>p.nu_iso,
        "athinput_file"=>basename(deck), "athinput_sha256"=>hashes[deck], "config_hash"=>cfg.hash,
        "halpha_table_file"=>basename(tables.halpha.path), "halpha_table_sha256"=>hashes[tables.halpha.path],
        "xray_table_file"=>basename(tables.xray.path), "xray_table_sha256"=>hashes[tables.xray.path],
        "reducer_sha256"=>hashes[@__FILE__], "emissivity_kernel_sha256"=>hashes[kernel],
        "parameters_sha256"=>hashes[joinpath(repo,"parameters.jl")],
        "reader_sha256"=>hashes[joinpath(repo,"file_reader.jl")])
    if slice_only
        attr["product"] = "slice"
        attr["estimator"] = "Intrinsic native-cell volume emissivity at the x3 midplane"
    else
        dx, dy, dz = plane.spacing_kpc .* (p.units.length_cgs / p.units.length_kpc)
        merge!(attr, Dict(
            "estimator"=>"Native-cell optically thin intensity at z=0: sum(epsilon * dz_cm) * sr_per_arcsec2 / (4*pi); no beam, absorption or masks",
            "projection_units"=>"erg s^-1 cm^-2 arcsec^-2", "redshift"=>0.0,
            "solid_angle_sr_per_arcsec2"=>EMISSION_MAP_SOLID_ANGLE, "dz_cm"=>dz, "pixel_area_cm2"=>dx*dy))
    end
    if reuse && isfile(output)
        validate_emission_cache(output, attr, plane; slice_only)
        @info "Reusing validated native emission cache" run file output
        return abspath(output)
    end
    @info "Reducing intrinsic emission" run file time_code=times[i] slice_only
    maps = slice_only ? native_emission_slice(path, p, tables) : native_emission_maps(path, p, tables)
    (filesize(path),mtime(path)) == (stamp.size,stamp.mtime) || error("Source changed during reduction")
    for (file,hash) in hashes
        _emap_sha(file) == hash || error("Input or reducer changed during reduction: $file")
    end
    for key in keys(maps.slices)
        attr[string(key,"_slice_sha256")] = _emap_plane_hash(maps.slices[key])
        slice_only || (attr[string(key,"_projection_sha256")] = _emap_plane_hash(maps.projections[key]))
    end
    if !slice_only
        isapprox(attr["dz_cm"], maps.dz_cm) && isapprox(attr["pixel_area_cm2"], maps.pixel_area_cm2) ||
            error("Projection geometry disagrees with the native grid")
        merge!(attr, Dict(
            "batch_blocks"=>maps.batch,
            "halpha_luminosity_erg_s"=>maps.luminosities[1], "xray_luminosity_erg_s"=>maps.luminosities[2]))
    end
    mkpath(dirname(abspath(output)))
    tmp, io = mktemp(dirname(abspath(output))); close(io)
    try
        h5open(tmp,"w") do f
            for (k,v) in attr; HDF5.attributes(f)[k] = v; end
            f["x_kpc"] = maps.x_kpc; f["y_kpc"] = maps.y_kpc
            for key in (:halpha, :xray)
                f["slice/$key"] = maps.slices[key]
                slice_only || (f["projection/$key"] = maps.projections[key])
            end
        end
        mv(tmp, output)
    finally
        isfile(tmp) && rm(tmp)
    end
    return abspath(output)
end

if abspath(PROGRAM_FILE) == @__FILE__
    positional = filter(a -> !startswith(a,"--"), ARGS)
    options = filter(a -> startswith(a,"--"), ARGS)
    all(o -> o in ("--slice-only","--reuse") || occursin(r"^--expect-grid=[1-9][0-9]*$",o) ||
             startswith(o, "--expect-time="), options) &&
        length(positional) in (2,3) ||
        error("Usage: production/emission_map_data.jl RUN OUTPUT.h5 [OUT2_INDEX] [--slice-only] [--expect-grid=N] [--expect-time=T] [--reuse]")
    grid_args = filter(o -> startswith(o,"--expect-grid="), options)
    grid = isempty(grid_args) ? nothing : parse(Int,split(only(grid_args),'=')[2])
    time_args = filter(o -> startswith(o,"--expect-time="), options)
    time_code = isempty(time_args) ? nothing : parse(Float64,split(only(time_args),'=';limit=2)[2])
    index = length(positional)==3 ? parse(Int,positional[3]) : nothing
    println(write_emission_map_cache(positional[1], positional[2]; index, expected_grid=grid, expected_time=time_code,
            slice_only="--slice-only" in options, reuse="--reuse" in options))
end
