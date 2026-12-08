using HDF5
using DataFrames
using DelimitedFiles
using OhMyThreads: tmap

if !@isdefined(_MACHINE_LOADED)
    include("machine.jl")   # MACHINE, data_root(), on_cluster() — path resolution
    const _MACHINE_LOADED = true
end

"""
    _athdf_level(file, filename) -> Int

The single refinement level every MeshBlock in an open `.athdf` sits on.

`0` for an ordinary single-level run; `1` for a run restarted with
`<mesh>/refinement = adaptive` + `numlevel = 2`, where Athena++'s AMR splits EVERY
MeshBlock exactly once and the mesh stays uniform at the finer level. A genuinely
mixed-level (SMR/AMR) mesh has no single answer and is an error here.

`Levels`/`MaxLevel` are optional: Athena++ always writes them, but the synthetic files
in `test/test_reader.jl` do not, so their absence means "single level".
"""
function _athdf_level(file, filename::AbstractString)
    levels = haskey(file, "Levels") ? Int.(read(file, "Levels")) : Int[]
    level = if !isempty(levels)
        allequal(levels) || error(
            "read_hdf5: $(basename(filename)) is a genuinely MIXED-level (SMR/AMR) mesh " *
            "— blocks at levels $(sort(unique(levels))). This reader assembles one uniform " *
            "Cartesian array and cannot represent that. Only a single-level mesh, or a " *
            "UNIFORMLY refined one (every block at the same level), is supported.")
        first(levels)
    elseif haskey(HDF5.attributes(file), "MaxLevel")
        Int(read_attribute(file, "MaxLevel"))
    else
        0
    end
    level >= 0 || error("read_hdf5: $(basename(filename)) reports a negative level $level.")
    return level
end

"""
    athdf_grid(filename::String) -> (; nx, level, refine_factor, root_grid_size)

The grid an `.athdf` actually holds, from its ATTRIBUTES only — no field data is read,
so this is cheap enough to call on a 20 TB snapshot.

`nx` is `root_grid_size .* 2^level`, i.e. the shape `read_hdf5` will return. Use this
(not `params.nx*`, which describes the athinput's ROOT mesh) whenever a caller needs the
resolution of a run that may have been uniformly refined at restart.
"""
function athdf_grid(filename::String)
    h5open(filename, "r") do file
        root  = Int.(read_attribute(file, "RootGridSize"))
        level = _athdf_level(file, filename)
        f     = 2^level
        return (nx = Tuple(root .* f), level = level, refine_factor = f,
                root_grid_size = Tuple(root))
    end
end

"""Validate geometry and field layout before reading any primitive arrays."""
function native_uniform_grid(f, path, p, requested_fields)
    String(read_attribute(f, "Coordinates")) == "cartesian" || error("Expected a Cartesian grid")
    level = _athdf_level(f, path)  # Refuses mixed refinement levels.
    root = Tuple(Int.(read_attribute(f, "RootGridSize")))
    root == (p.nx1, p.nx2, p.nx3) || error("Deck and snapshot root dimensions disagree")
    nx = root .* (2^level)
    mb = Tuple(Int.(read_attribute(f, "MeshBlockSize")))
    all(>(1), nx) && all(>(0), mb) && all(iszero, nx .% mb) || error("Invalid meshblock tiling")
    nb = Int(read_attribute(f, "NumMeshBlocks"))
    counts = nx .÷ mb
    loc = Int.(read(f, "LogicalLocations"))
    nb == prod(counts) && size(loc) == (3, nb) || error("Incomplete meshblock coverage")
    all(d -> all(v -> 0 <= v < counts[d], loc[d,:]), 1:3) &&
        length(Set(Tuple(loc[:,b]) for b in 1:nb)) == nb || error("Missing or duplicate meshblock positions")

    lower = (p.x1min, p.x2min, p.x3min)
    upper = (p.x1max, p.x2max, p.x3max)
    spacing = (upper .- lower) ./ nx
    all(x -> isfinite(x) && x > 0, spacing) || error("Invalid deck bounds or spacing")
    for d in 1:3
        faces = read(f, "x$(d)f")
        size(faces) == (mb[d]+1, nb) || error("Invalid x$(d) face dimensions")
        tol = min(1e-3 * spacing[d], 8eps(eltype(faces)) * max(abs(lower[d]), abs(upper[d]), spacing[d]))
        for b in 1:nb, i in 0:mb[d]
            expected = lower[d] + (loc[d,b]*mb[d]+i) * spacing[d]
            abs(faces[i+1,b] - expected) <= tol || error("Nonuniform or inconsistent x$(d) faces")
        end
    end

    datasets = String.(read_attribute(f, "DatasetNames"))
    nvars = Int.(read_attribute(f, "NumVariables"))
    names = String.(read_attribute(f, "VariableNames"))
    length(datasets) == length(nvars) && sum(nvars) == length(names) &&
        allunique(names) || error("Ambiguous Athena field metadata")
    fields = Dict{String,Tuple{String,Int}}()
    offset = 0
    for (ds, n) in zip(datasets, nvars)
        for j in 1:n
            name = names[offset+j]
            name in requested_fields && (fields[name] = (ds,j))
        end
        offset += n
    end
    all(k -> haskey(fields,k), requested_fields) || error("Snapshot requires fields $(join(requested_fields, ", "))")
    for (ds, _) in values(fields)
        data = f[ds]
        try
            n = nvars[only(findall(==(ds),datasets))]
            size(data) == (mb...,nb,n) || error("Unexpected dataset dimensions in $ds")
        finally
            close(data)
        end
    end
    return (; nx, mb, nb, level, loc, lower, spacing, fields)
end


"""
    read_hdf5(filename::String)

Read an Athena++ HDF5 file and return data as 3D arrays.

Handles both a single-level mesh and a UNIFORMLY refined one (every MeshBlock at the
same level — what `<mesh>/refinement = adaptive` + `numlevel = 2` produces on a restart).
The returned arrays are always sized for the grid the DATA lives on,
`RootGridSize * 2^level`, which for a single-level file is `RootGridSize` exactly as
before. A genuinely mixed-level (SMR/AMR) mesh is refused with an error rather than
silently reassembled into a wrong-shaped or partly-unwritten cube.

# Arguments
- `filename::String`: Path to the .athdf file

# Returns
- `Dict`: Dictionary containing:
    - `"time"`: Simulation time (Float64)
    - `"cycle"`: Cycle number (Int)
    - `"x1"`, `"x2"`, `"x3"`: 1D coordinate arrays (cell centers)
    - Variable names (e.g., `"rho"`, `"press"`, `"Bcc1"`): 3D arrays (nx1, nx2, nx3)
    - `"nx"`: `(nx1, nx2, nx3)` of the assembled arrays — the grid the DATA lives on.
      Take the cell counts from HERE, not from `params.nx*`, which describes the
      athinput's ROOT mesh and is 2× too small per axis on a uniformly refined run.
    - `"level"`, `"refine_factor"` (= `2^level`), `"root_grid_size"`: refinement metadata.
"""
function read_hdf5(filename::String)
    data = Dict{String,Any}()
    
    h5open(filename, "r") do file
        # Read metadata from Athena++ HDF5 file
        data["time"] = read_attribute(file, "Time")
        data["cycle"] = read_attribute(file, "NumCycles")
        
        # Get grid info
        meshblock_size = read_attribute(file, "MeshBlockSize")  # (nx1, nx2, nx3) per block
        num_meshblocks = read_attribute(file, "NumMeshBlocks")  # Number of meshblocks
        root_grid_size = read_attribute(file, "RootGridSize")   # Total cells at ROOT level

        # Uniform refinement
        # `RootGridSize` is the ROOT grid, which is NOT the data grid when the run was
        # restarted with <mesh>/refinement = adaptive + numlevel = 2 (every MeshBlock
        # split exactly once, so a 1024³ root carries an effectively uniform 2048³ mesh).
        # `LogicalLocations` are block indices AT THE BLOCK'S OWN LEVEL, so the existing
        # `loc * meshblock_size` placement is already correct once the destination array
        # is sized for that level. `level` is 0 for a single-level file, hence
        # `refine_factor == 1` and every number below is bit-identical to the old code.
        #
        level = _athdf_level(file, filename)
        refine_factor = 2^level

        # Convert root grid size to integers and scale to the level the data lives on
        nx1, nx2, nx3 = Int.(root_grid_size) .* refine_factor
        mb_nx1, mb_nx2, mb_nx3 = Int.(meshblock_size)

        # Record what we resolved so callers take the grid from the DATA, never from the
        # athinput's root mesh (`params.nx*`/`params.dx*` describe the root grid).
        data["level"] = level
        data["refine_factor"] = refine_factor
        # Tuples, not Vectors: several memory-budget helpers sum `sizeof` over every
        # `v isa AbstractArray` in this Dict, and metadata must not be mistaken for a field.
        data["root_grid_size"] = Tuple(Int.(root_grid_size))
        data["nx"] = (nx1, nx2, nx3)

        # The block count must tile the resolved grid exactly; if it does not, the file is
        # not what we think it is and every index below would be silently wrong.
        let want = (nx1 ÷ mb_nx1) * (nx2 ÷ mb_nx2) * (nx3 ÷ mb_nx3)
            (nx1 % mb_nx1 == 0 && nx2 % mb_nx2 == 0 && nx3 % mb_nx3 == 0 &&
             want == Int(num_meshblocks)) || error(
                "read_hdf5: $(basename(filename)) does not tile: root $(Int.(root_grid_size)) " *
                "× 2^$level = ($nx1, $nx2, $nx3) in blocks of ($mb_nx1, $mb_nx2, $mb_nx3) " *
                "needs $want MeshBlocks, but the file has $(Int(num_meshblocks)).")
        end
        
        # Logical locations for block placement (integer indices of the block in the root grid)
        # Shape: (3, NBlocks) - each column is (i1, i2, i3) offset for a block
        logical_locations = read(file, "LogicalLocations")
        
        # Read coordinate arrays for every block - shape: (mb_nx, NBlocks)
        x1v, x2v, x3v = read(file, "x1v"), read(file, "x2v"), read(file, "x3v")
        # Build full coordinate arrays for the root grid
        x1_full, x2_full, x3_full = zeros(Float64, nx1), zeros(Float64, nx2), zeros(Float64, nx3)
        
        # Loop over all blocks and build the full coordinate arrays
        for mb in 1:num_meshblocks
            # logical_locations[:, mb] gives (i1, i2, i3) for block mb
            # Calculate the starting index of the block in the root grid
            i1_start = Int(logical_locations[1, mb]) * mb_nx1 + 1
            i2_start = Int(logical_locations[2, mb]) * mb_nx2 + 1
            i3_start = Int(logical_locations[3, mb]) * mb_nx3 + 1
            
            # x1v[:, mb] gives coordinates within the block mb
            # Convert indixes within the block to indixes in the root grid
            x1_full[i1_start:i1_start+mb_nx1-1] = x1v[:, mb]
            x2_full[i2_start:i2_start+mb_nx2-1] = x2v[:, mb]
            x3_full[i3_start:i3_start+mb_nx3-1] = x3v[:, mb]
        end
        
        # Store the full coordinate arrays in the data dictionary
        data["x1"], data["x2"], data["x3"] = x1_full, x2_full, x3_full
        
        # Read variable names and dataset names
        dataset_names = read_attribute(file, "DatasetNames")
        variable_names = read_attribute(file, "VariableNames")
        num_variables = read_attribute(file, "NumVariables")
        
        # Read each dataset and reconstruct full 3D arrays for all physical variables
        var_idx = 1
        for (i, dataset_name) in enumerate(dataset_names)
            # Dataset shape: (mb_nx1, mb_nx2, mb_nx3, nblocks, nvars)
            dataset = read(file, dataset_name)
            nvars = num_variables[i]
            
            # Loop over all variables in the dataset
            for j in 1:nvars
                varname = variable_names[var_idx]
                
                # Create full 3D array with shape (nx1, nx2, nx3)
                field = zeros(Float32, nx1, nx2, nx3)
                
                # Fill in data from each MeshBlock
                for mb in 1:num_meshblocks
                    i1_start = Int(logical_locations[1, mb]) * mb_nx1 + 1
                    i2_start = Int(logical_locations[2, mb]) * mb_nx2 + 1
                    i3_start = Int(logical_locations[3, mb]) * mb_nx3 + 1
                    
                    i1_end = i1_start + mb_nx1 - 1
                    i2_end = i2_start + mb_nx2 - 1
                    i3_end = i3_start + mb_nx3 - 1
                    
                    # dataset shape: (mb_nx1, mb_nx2, mb_nx3, nblocks, nvars)
                    # Extract block data: (mb_nx1, mb_nx2, mb_nx3)
                    block_data = dataset[:, :, :, mb, j]
                    # Fill the corresponding cells in the full 3D array with the block data
                    field[i1_start:i1_end, i2_start:i2_end, i3_start:i3_end] = block_data
                end
                
                data[varname] = field
                var_idx += 1
            end
        end
    end
    
    return data
end

"""
    read_hdf5_midplane(filename::String) -> Dict

Read ONLY the mid-plane of an Athena++ HDF5 file, without ever materialising the cube.

`read_hdf5` holds the whole `hydro` dataset AND every assembled field at once, which is
~137 GB at 1024³ and ~1.1 TB at 2048³ — beyond the ordinary configured SKX/SPR/ICX nodes. The snapshot-map
figure needs one `k` plane, so this reads a single HDF5 hyperslab per MeshBlock that
touches that plane and skips every other block on disk. At 2048³ that is ~270 MB.

The returned Dict is shape-compatible with `read_hdf5` except that the field arrays are
`(nx1, nx2, 1)` and the plane to index is `data["k_mid"] = 1`; `"x1"`, `"x2"`, `"x3"` are
still the FULL coordinate vectors (1-D, negligible) so callers can label axes as usual.
Consumers must therefore take the plane index from `data["k_mid"]` when it is present —
`midplane_slices` does — rather than recomputing it from `length(data["x3"])`.

The plane chosen is exactly the one `read_hdf5` + `midplane_slices` would have used
(Julia index `nx3 ÷ 2`), so the cache this produces is identical to the full-read cache.
Uniform refinement is handled exactly as in `read_hdf5`.
"""
function read_hdf5_midplane(filename::String)
    data = Dict{String,Any}()

    h5open(filename, "r") do file
        data["time"]  = read_attribute(file, "Time")
        data["cycle"] = read_attribute(file, "NumCycles")

        meshblock_size = read_attribute(file, "MeshBlockSize")
        num_meshblocks = Int(read_attribute(file, "NumMeshBlocks"))
        root_grid_size = read_attribute(file, "RootGridSize")

        level         = _athdf_level(file, filename)
        refine_factor = 2^level
        nx1, nx2, nx3 = Int.(root_grid_size) .* refine_factor
        mb_nx1, mb_nx2, mb_nx3 = Int.(meshblock_size)

        data["level"]          = level
        data["refine_factor"]  = refine_factor
        data["root_grid_size"] = Tuple(Int.(root_grid_size))
        data["nx"]             = (nx1, nx2, nx3)

        logical_locations = read(file, "LogicalLocations")

        # The plane a full read would have sliced: Julia index nx3 ÷ 2 (see the k_mid
        # default in midplane_slices). Convert to the owning block row and the index
        # inside it.
        k_julia = nx3 ÷ 2
        k0      = k_julia - 1                    # 0-based global
        kb      = k0 ÷ mb_nx3                    # block index along x3
        kl      = k0 - kb * mb_nx3 + 1           # 1-based index inside that block

        # Full 1-D coordinate vectors: (nblocks × mb_nx) values, trivial next to a cube.
        x1v, x2v, x3v = read(file, "x1v"), read(file, "x2v"), read(file, "x3v")
        x1_full, x2_full, x3_full = zeros(Float64, nx1), zeros(Float64, nx2), zeros(Float64, nx3)
        for mb in 1:num_meshblocks
            i1 = Int(logical_locations[1, mb]) * mb_nx1 + 1
            i2 = Int(logical_locations[2, mb]) * mb_nx2 + 1
            i3 = Int(logical_locations[3, mb]) * mb_nx3 + 1
            x1_full[i1:(i1 + mb_nx1 - 1)] = x1v[:, mb]
            x2_full[i2:(i2 + mb_nx2 - 1)] = x2v[:, mb]
            x3_full[i3:(i3 + mb_nx3 - 1)] = x3v[:, mb]
        end
        data["x1"], data["x2"], data["x3"] = x1_full, x2_full, x3_full
        data["k_mid"]        = 1                 # the only plane the field arrays hold
        data["k_mid_global"] = k_julia           # where it sits in the full cube

        dataset_names  = read_attribute(file, "DatasetNames")
        variable_names = read_attribute(file, "VariableNames")
        num_variables  = read_attribute(file, "NumVariables")

        var_idx = 1
        for (i, dataset_name) in enumerate(dataset_names)
            dset  = file[dataset_name]           # NOT read(...) — stays on disk
            nvars = Int(num_variables[i])
            fields = [zeros(Float32, nx1, nx2, 1) for _ in 1:nvars]

            nread = 0
            for mb in 1:num_meshblocks
                Int(logical_locations[3, mb]) == kb || continue   # block misses the plane
                i1 = Int(logical_locations[1, mb]) * mb_nx1 + 1
                i2 = Int(logical_locations[2, mb]) * mb_nx2 + 1
                # ONE hyperslab per block: (mb_nx1, mb_nx2, nvars), scalar dims dropped.
                blk = dset[:, :, kl, mb, :]
                for j in 1:nvars
                    fields[j][i1:(i1 + mb_nx1 - 1), i2:(i2 + mb_nx2 - 1), 1] = @view blk[:, :, j]
                end
                nread += 1
            end

            # Every cell of the plane must have been written exactly once.
            want = (nx1 ÷ mb_nx1) * (nx2 ÷ mb_nx2)
            nread == want || error(
                "read_hdf5_midplane: $(basename(filename)) — plane k=$k_julia needed $want " *
                "MeshBlocks at block-row $kb but $nread matched. The file's LogicalLocations " *
                "are inconsistent with RootGridSize × 2^$level = ($nx1, $nx2, $nx3).")

            for j in 1:nvars
                data[variable_names[var_idx]] = fields[j]
                var_idx += 1
            end
        end
    end

    return data
end

"""
    print_hdf5_info(filename::String)

Print detailed information about an Athena++ HDF5 file structure.
"""
function print_hdf5_info(filename::String)
    h5open(filename, "r") do file
        println("=" ^ 70)
        println("Athena++ HDF5 File: ", basename(filename))
        println("=" ^ 70)
        
        # Metadata
        println("\n---------- Metadata ----------")
        println("Time:           ", round(read_attribute(file, "Time"), digits=3), " [Myr]")
        println("Cycle:          ", read_attribute(file, "NumCycles"))
        println("Coordinates:    ", read_attribute(file, "Coordinates"))
        
        # Grid info
        println("\n---------- Grid Info ----------")
        root_size = read_attribute(file, "RootGridSize")
        mb_size = read_attribute(file, "MeshBlockSize")
        num_mb = read_attribute(file, "NumMeshBlocks")
        println("Total number of cells: ", root_size)
        println("Number of cells per meshblock: ", mb_size)
        println("Number of meshBlocks: ", num_mb)
        
        # Dataset info
        println("\n---------- Datasets ----------")
        dataset_names = read_attribute(file, "DatasetNames")
        variable_names = read_attribute(file, "VariableNames")
        num_variables = read_attribute(file, "NumVariables")
        
        for (i, ds_name) in enumerate(dataset_names)
            if haskey(file, ds_name)
                ds = file[ds_name]
                println("  $ds_name: shape = ", size(read(ds)), ", nvars = ", num_variables[i])
            end
        end
        
        println("\n---------- Variables ----------")
        println("  ", variable_names)
        
        # Coordinate arrays
        println("\n---------- Coordinate Arrays ----------")
        for name in ["x1v", "x2v", "x3v", "x1f", "x2f", "x3f"]
            if haskey(file, name)
                arr = read(file, name)
                println("  $name: shape = ", size(arr))
            end
        end
        
        # LogicalLocations
        if haskey(file, "LogicalLocations")
            ll = read(file, "LogicalLocations")
            println("\n---------- LogicalLocations ----------")
            println("  shape = ", size(ll))
        end
        
        println("\n" * "=" ^ 70)
    end
end

"""
    resolve_job_dir(run_name::AbstractString)

Resolve a simulation run name to a full output directory path, automatically
choosing between local and cluster storage.

- On Stampede3: `\$SCRATCH/<run_name>`
- Locally:      `../Data/<run_name>`

The machine test and both roots live in `machine.jl` ([`data_root`](@ref)); this
function only joins a name onto it, so it is the single place a path to data is
formed and `machine.jl` is the single place a machine fact is written down.

`run_name` may be given as a bare name (e.g. `"resistive_TI_256_turb"`) or as
a legacy local path (`"../Data/resistive_TI_256_turb"`); a leading `../Data/`
and any trailing slash are stripped before joining to the detected data root.
"""
function resolve_job_dir(run_name::AbstractString)
    # Accept legacy local paths so old configs keep working.
    name = replace(String(run_name), r"^\.\./Data/+" => "")
    name = rstrip(name, '/')
    return joinpath(data_root(), name)
end

"""
    probe_snapshots(job_dir::String, params::SimulationParameters)

Scan `job_dir` for `.athdf` files and return a sorted vector of named tuples
`(file, index, t_code, t_eddy)`.

The snapshot index is extracted from the filename pattern `*.out2.NNNNN.athdf`;
the time is read from each file's `Time` header attribute (a cheap
attribute-only open). Do NOT reconstruct it as `index * athdf_dt`: runs seeded
from a parent's restart file continue the parent's file numbering, and the
output `dt` may differ between parent and child, so the index carries no time
information. Times are normalised by the eddy turnover time from
`eddy_turnover_time` (parameters.jl), whose default measured rms speed is the
single source of truth — no Mach number is passed in.
"""
function probe_snapshots(job_dir::String, params)
    t_et = eddy_turnover_time(params)        # Eddy turnover time [code units]

    # Find all .athdf files in the job directory
    all_files = filter(f -> endswith(f, ".athdf"), readdir(job_dir))
    isempty(all_files) && error("No .athdf files found in $job_dir")

    snapshots = NamedTuple{(:file, :index, :t_code, :t_eddy), Tuple{String,Int,Float64,Float64}}[]

    # Loop through all .athdf files and extract the output index and time
    for fname in all_files
        m = match(r"\.(\d+)\.athdf$", fname)
        m === nothing && continue           # Skip if the filename does not match the pattern
        idx    = parse(Int, m.captures[1])  # Extract the output index
        t_code = h5open(joinpath(job_dir, fname), "r") do file
            Float64(read_attribute(file, "Time"))   # Snapshot time in code units
        end
        t_norm = t_code / t_et              # Compute the snapshot time normalized by the eddy turnover time
        push!(snapshots, (file=fname, index=idx, t_code=t_code, t_eddy=t_norm))
    end
    # Sort the snapshots chronologically (equivalent to index order within one
    # run, but robust if a directory ever mixes parent- and child-numbered files)
    sort!(snapshots, by = s -> s.t_code)
    return snapshots
end

"""
    select_snapshots(snapshots, t_start, t_end; n=5, method=:linear)

From the sorted snapshot list, select `n` snapshots evenly spaced in `t/t_eddy ∈ [t_start, t_end]`.

# Keyword Arguments
- `n::Int=5`: Number of snapshots to select; `n=1` selects the latest in the window.
- `method::Symbol=:linear`: Spacing method.
    - `:linear` — target times are evenly spaced in linear scale.
    - `:log`    — target times are evenly spaced in log₁₀ scale
                  (denser sampling at early stages).
"""
function select_snapshots(snapshots, t_start::Real, t_end::Real; n::Int=5, method::Symbol=:linear)
    n >= 1 || throw(ArgumentError("n must be positive, got $n"))
    method in (:linear, :log) || error("Unknown method :$method. Use :linear or :log.")
    method == :log && t_start <= 0 && error("Log spacing requires t_start > 0, got $t_start")
    # Filter the snapshots by the time window using the normalized time
    in_window = filter(s -> t_start ≤ s.t_eddy ≤ t_end, snapshots)
    isempty(in_window) && error("No snapshots found in t/t_eddy ∈ [$t_start, $t_end]")

    # A length-one range with different endpoints throws in Julia. A single
    # diagnostic row represents the latest available state, like the skin driver.
    n == 1 && return [in_window[argmax(i -> in_window[i].t_eddy, eachindex(in_window))]]

    # If the number of snapshots in the window is ≤ n, return all of them
    if length(in_window) ≤ n
        return in_window
    end

    # Build target times according to the chosen method
    if method == :linear
        target_times = range(t_start, t_end, length=n)
    elseif method == :log
        t_start ≤ 0 && error("Log spacing requires t_start > 0, got t_start = $t_start")
        target_times = 10 .^ range(log10(t_start), log10(t_end), length=n)
    else
        error("Unknown method :$method. Use :linear or :log.")
    end

    # For each target time, pick the closest snapshot
    selected = similar(in_window, 0)
    available = collect(eachindex(in_window))

    for t_target in target_times
        # Find the available snapshot closest to t_target
        _, best_pos = findmin(i -> abs(in_window[i].t_eddy - t_target), available)
        best_idx = available[best_pos]
        push!(selected, in_window[best_idx])
        deleteat!(available, best_pos)
    end

    # Return in chronological order
    sort!(selected, by = s -> s.t_eddy)
    return selected
end

"""
    load_snapshots(job_dir::String, selected_snaps)

Read HDF5 files for each selected snapshot and return a vector of NamedTuples
`(t_eddy, data)` ready for `plot_evolution`.

# Arguments
- `job_dir`: Path to the simulation output directory.
- `selected_snaps`: Vector of named tuples from `select_snapshots`, each
  containing at least `file::String` and `t_eddy::Float64`.

# Returns
- `Vector{NamedTuple{(:t_eddy, :data), Tuple{Float64, Dict{String,Any}}}}`
"""
function load_snapshots(job_dir::String, selected_snaps)
    n = length(selected_snaps)
    n == 0 && return NamedTuple{(:t_eddy, :data), Tuple{Float64, Dict{String,Any}}}[]

    # Read selected snapshots concurrently only with a thread-safe HDF5 build.
    # Reserve the complete selected-data footprint before choosing task count.
    fsize  = maximum(filesize(joinpath(job_dir, s.file)) for s in selected_snaps)
    budget = 0.6 * Sys.total_memory() - n * fsize
    ntasks = clamp(fsize > 0 ? floor(Int, budget / (2 * fsize)) : n,
                   1, min(n, Threads.nthreads()))
    println("  Loading $n snapshot(s), $ntasks concurrent on $(Threads.nthreads()) thread(s) …")

    # `tmap` preserves input order, so the returned vector stays chronological.
    return tmap(eachindex(selected_snaps); ntasks = ntasks) do i
        snap = selected_snaps[i]
        data = read_hdf5(joinpath(job_dir, snap.file))
        println("  Loaded [$i/$n]  $(snap.file)  (t/t_eddy = $(round(snap.t_eddy, digits = 2)))")
        (t_eddy = snap.t_eddy, data = data)
    end
end

"""
    read_athinput(filename::String)

Read an Athena++ input file (athinput) and extract simulation parameters.

# Arguments
- `filename::String`: Path to the athinput file

# Returns
- `Dict{String,Any}`: Dictionary containing all parsed parameters organized by block.
  Also includes commonly used parameters at the top level for convenience:
    - `"problem_id"`: Problem ID
    - `"dt"`: Time step of athdf outputs
    - `"x1min"`, `"x1max"`, `"x2min"`, `"x2max"`, `"x3min"`, `"x3max"`: Domain bounds
    - `"nx1"`, `"nx2"`, `"nx3"`: Number of cells in each direction
    - `"gamma"`: Adiabatic index
    - `"rho0"`, `"pgas0"`, `"beta"`: Initial density, pressure, and plasma beta
    - `"kappa_iso"`, `"nu_iso"`, `"eta_ohm"`: Diffusion coefficients
    - `"tlim"`: Simulation time limit
    - `"cfl_number"`: CFL number
"""
function read_athinput(filename::String)
    params = Dict{String,Any}()
    current_block = ""
    
    open(filename, "r") do file
        for line in eachline(file)
            # Strip whitespace
            line = strip(line)
            
            # Skip empty lines
            isempty(line) && continue
            
            # Skip comment-only lines (lines starting with #)
            startswith(line, "#") && continue
            
            # Check for block header (e.g., <mesh>, <problem>)
            if startswith(line, "<") && endswith(split(line)[1], ">")
                # Extract block name between < and >
                block_match = match(r"<(\w+)>", line)
                if block_match !== nothing
                    current_block = block_match.captures[1]
                    # Initialize block dictionary if it doesn't exist
                    if !haskey(params, current_block)
                        params[current_block] = Dict{String,Any}()
                    end
                end
                continue
            end
            
            # Parse key = value pairs
            if contains(line, "=") && !isempty(current_block)
                # Split on first '=' only
                parts = split(line, "=", limit=2)
                if length(parts) == 2
                    key = strip(parts[1])
                    value_str = strip(parts[2])
                    
                    # Remove inline comments (everything after #)
                    if contains(value_str, "#")
                        value_str = strip(split(value_str, "#")[1])
                    end
                    
                    # Try to parse the value
                    value = parse_athinput_value(value_str)
                    
                    # Store in block dictionary
                    params[current_block][key] = value
                end
            end
        end
    end
    
    # Extract commonly used parameters to top level for convenience
    # Problem parameters
    if haskey(params, "job")
        job = params["job"]
        for key in ["problem_id"]
            if haskey(job, key)
                params[key] = job[key]
            end
        end
    end

    # Output parameters
    if haskey(params, "output2")
        athdf = params["output2"]
        for key in ["dt"]
            if haskey(athdf, key)
                params["athdf_dt"] = athdf[key]
            end
        end
    end

    # Mesh parameters
    if haskey(params, "mesh")
        mesh = params["mesh"]
        for key in ["x1min", "x1max", "x2min", "x2max", "x3min", "x3max", "nx1", "nx2", "nx3"]
            if haskey(mesh, key)
                params[key] = mesh[key]
            end
        end
    end
    
    # Hydro parameters
    if haskey(params, "hydro")
        hydro = params["hydro"]
        for key in ["gamma"]
            if haskey(hydro, key)
                params[key] = hydro[key]
            end
        end
    end
    
    # Problem parameters
    if haskey(params, "problem")
        problem = params["problem"]
        for key in ["rho0", "pgas0", "beta", "kappa_iso", "nu_iso", "eta_ohm"]
            if haskey(problem, key)
                params[key] = problem[key]
            end
        end
    end
    
    return params
end

"""
    parse_athinput_value(value_str::AbstractString)

Parse a string value from athinput file into appropriate Julia type.
Handles integers, floats (including scientific notation), and strings.
"""
function parse_athinput_value(value_str::AbstractString)
    # Try to parse as integer first
    int_val = tryparse(Int64, value_str)
    if int_val !== nothing
        return int_val
    end
    
    # Try to parse as float (handles scientific notation like 1.6667 or 1.0e-3)
    float_val = tryparse(Float64, value_str)
    if float_val !== nothing
        return float_val
    end
    
    # Return as string if not a number
    return String(value_str)
end

"""
    read_hst(job_dir::String) -> DataFrame

Read the Athena++ `.hst` history file in `job_dir` and return its contents as a `DataFrame`.

Column names are parsed from the header comment line, whose entries have the form
`[n]=name`; `name` may contain internal whitespace (`Mean Ms`, `Edot cool`) and
punctuation (`Qohm/Einj Ha`) — Athena++ writes user history names verbatim through
`"[%d]=%-7s "` (`outputs/history.cpp`), so no name is ever truncated and the generic
parse picks up newly enrolled user columns with no change here.

**Ragged files.** Athena++ writes the header only on the very first dump
(`file_number == 0`) and otherwise *appends* to the same file, so a run that is restarted
after the pgen enrolls extra `EnrollUserHistoryOutput` columns ends up with rows WIDER
than its own header — and a file stitched from several segments can carry more than one
header line. Rather than erroring on the row-width mismatch (the old behaviour), this
reader takes the widest header found as the schema, pads short rows with `NaN`, and, if
the data are wider still than every header, names the surplus columns `col<n>` and warns.
Missing entries therefore surface as `NaN` instead of aborting the whole report.

# Arguments
- `job_dir::String`: Directory holding exactly one `.hst` file.

# Returns
- `DataFrame` with one column per variable in the (widest) header.
"""
function read_hst(job_dir::String)
    hst_files = filter(f -> endswith(f, ".hst"), readdir(job_dir))
    isempty(hst_files) && error("No .hst file found in $job_dir")
    length(hst_files) > 1 && @warn "Multiple .hst files in $job_dir; using $(hst_files[1])"
    file_path = joinpath(job_dir, hst_files[1])

    # Split into header comment lines and data lines
    # A header is any comment line carrying the "[1]=" tag; the "# Athena++ history data"
    # descriptor and any other comment is ignored. Data lines are collected from the whole
    # file (not just after the first header) so a concatenated/restarted file still parses.
    header_lines = String[]
    data_lines   = String[]
    for line in eachline(file_path)
        s = strip(line)
        isempty(s) && continue
        if startswith(s, '#')
            occursin(r"\[1\]=", s) && push!(header_lines, String(s))
        else
            push!(data_lines, String(s))
        end
    end
    isempty(header_lines) && error("Could not locate a '# [1]=…' header line in $file_path")
    isempty(data_lines)   && error("No data rows found in $file_path")

    # Parse column names
    # Format:  # [1]=time     [2]=dt     ... [14]=Mean Ms [15]=Mean Ma ...
    # Match each  [n]=<name>  block with a look-ahead for the next [n+1]= tag (or end of line),
    # so names containing spaces survive intact.
    parse_header(h) = String[strip(m.captures[1])
                             for m in eachmatch(r"\[\d+\]=(.+?)(?=\s*\[\d+\]=|$)",
                                                lstrip(h, ['#', ' ']))]
    # Later segments only ever APPEND user columns, so the widest header is the full schema.
    # (Real files routinely carry several: the 1024³ run's .hst is stitched from six restart
    # segments.) Enforce that assumption rather than trusting it — if some future pgen edit
    # REORDERS or REMOVES a column instead of appending, the narrow segment's values would be
    # silently filed under the wrong names, which is far worse than a loud read failure.
    headers   = map(parse_header, header_lines)
    col_names = argmax(length, headers)
    isempty(col_names) && error("No column names found in the header of $file_path")
    for h in headers
        h == col_names[1:length(h)] && continue
        k = findfirst(i -> h[i] != col_names[i], eachindex(h))
        error("$(basename(file_path)) mixes incompatible history schemas: a $(length(h))-column " *
              "header has \"$(h[k])\" in slot $k where the widest ($(length(col_names))-column) " *
              "header has \"$(col_names[k])\". Columns must only ever be APPENDED across " *
              "restarts; split this file at the schema change.")
    end

    # Read numeric data, reconciling ragged rows against the schema
    rowvals = [parse.(Float64, split(l)) for l in data_lines]
    ncols   = length(col_names)
    widest  = maximum(length, rowvals)
    if widest > ncols
        @warn "$(basename(file_path)): $(widest - ncols) data column(s) beyond the header " *
              "(a restart enrolled extra history outputs without re-emitting the header). " *
              "Naming them col$(ncols + 1)…col$(widest); re-run from t=0 to get real names."
        append!(col_names, ["col$(k)" for k in (ncols + 1):widest])
        ncols = widest
    end
    nshort = count(v -> length(v) < ncols, rowvals)
    nshort > 0 && @warn "$(basename(file_path)): $nshort of $(length(rowvals)) rows are " *
                        "narrower than the $ncols-column schema; padding with NaN."

    data = fill(NaN, length(rowvals), ncols)
    for (i, v) in enumerate(rowvals)
        @inbounds data[i, 1:length(v)] .= v
    end

    # `makeunique` guards the synthetic col<n> names against colliding with a real one.
    return DataFrame(data, col_names; makeunique = true)
end

# Names of the four explicit-dissipation history columns enrolled by `resistive_TI.cpp`
# (`hst_dissipation`).  Each is ALREADY divided by the OU injection rate Ėinj =
# `<problem>/dedt` inside the pgen and then summed over MeshBlocks/MPI ranks, so the number
# in the file is the box (or Hα-window) explicit dissipation as a dimensionless FRACTION of
# the injected power — do NOT divide by `dedt` again, and do NOT normalise by the domain
# volume the way `"Mean Ms"` (a volume integral) has to be.
const HST_DISS_COLUMNS = (ohm_tot  = "Qohm/Einj",
                          ohm_win  = "Qohm/Einj Ha",
                          visc_tot = "Qvis/Einj",
                          visc_win = "Qvis/Einj Ha")

# Use common limits for panels displaying normalized history heating rates.
const HEAT_RATIO_YLIMS = (1.0e-2, 2.0e0)   # ∫Q dV / Ėinj;   labelled decades 10⁻² … 10⁰

"""
    hst_dissipation_ratios(hst) -> NamedTuple | Nothing

Pull the four explicit-dissipation fractions ([`HST_DISS_COLUMNS`](@ref)) out of a history
`DataFrame` (as returned by [`read_hst`](@ref)), together with the time column and the two
combined channels:

    (; time, ohm_tot, ohm_win, visc_tot, visc_win, all_tot, all_win)

all as `Vector{Float64}` of equal length, `time` in CODE units. `all_* = ohm_* + visc_*` is
the total explicit dissipation as a fraction of the injected power.

Returns `nothing` when `hst` is `nothing`, has no `time` column, or predates the pgen that
writes these columns (none of the four present). A run written by an older pgen that has
*some* of them yields `NaN` vectors for the absent channels — an **ideal** run is not that
case: it still writes its column, filled with exact zeros.
"""
function hst_dissipation_ratios(hst)
    hst === nothing && return nothing
    hasproperty(hst, :time) || return nothing
    any(hasproperty(hst, Symbol(c)) for c in HST_DISS_COLUMNS) || return nothing

    t   = Float64.(hst[:, "time"])
    col = name -> hasproperty(hst, Symbol(name)) ? Float64.(hst[:, name]) : fill(NaN, length(t))

    ohm_tot  = col(HST_DISS_COLUMNS.ohm_tot)
    ohm_win  = col(HST_DISS_COLUMNS.ohm_win)
    visc_tot = col(HST_DISS_COLUMNS.visc_tot)
    visc_win = col(HST_DISS_COLUMNS.visc_win)

    return (time = t, ohm_tot = ohm_tot, ohm_win = ohm_win,
            visc_tot = visc_tot, visc_win = visc_win,
            all_tot = ohm_tot .+ visc_tot, all_win = ohm_win .+ visc_win)
end

"""
    read_cool_table(filename::String)
 
Read an Athena++ cooling/heating table (whitespace-delimited text with a comment header).
 
The expected format is:
 
```
# T [K]   Cooling [erg cm^3 s^-1]   Heating [erg s^-1]
8912.5    1.325e-24                 1e-26
10000.0   1.59e-23                  1e-26
...
```
 
Comment lines (starting with `#`) are skipped.  Each data row must contain exactly three whitespace-separated numbers.
 
# Arguments
- `filename::String`: Path to the cooling-table text file.
 
# Returns
- `Dict{String,Vector{Float64}}` with keys:
    - `"T"`       — Temperature [K]
    - `"Lambda"`  — Cooling function Λ(T) [erg cm³ s⁻¹]
    - `"Gamma"`   — Heating rate per particle Γ(T) [erg s⁻¹]
"""
function read_cool_table(filename::String)
    T_vals      = Float64[]
    Lambda_vals = Float64[]
    Gamma_vals  = Float64[]
 
    open(filename, "r") do io
        for line in eachline(io)
            stripped = strip(line)
            # skip empty lines and comment lines
            (isempty(stripped) || startswith(stripped, "#")) && continue
 
            cols = split(stripped)
            length(cols) >= 3 || error("Malformed row in $filename: \"$stripped\"")
 
            push!(T_vals,      parse(Float64, cols[1]))
            push!(Lambda_vals, parse(Float64, cols[2]))
            push!(Gamma_vals,  parse(Float64, cols[3]))
        end
    end
 
    isempty(T_vals) && error("No data rows found in $filename")
 
    # Verify monotonicity (table must be sorted in ascending T for interpolation)
    if !issorted(T_vals)
        perm = sortperm(T_vals)
        T_vals      = T_vals[perm]
        Lambda_vals = Lambda_vals[perm]
        Gamma_vals  = Gamma_vals[perm]
    end
 
    return Dict{String,Vector{Float64}}(
        "T"      => T_vals,
        "Lambda" => Lambda_vals,
        "Gamma"  => Gamma_vals,
    )
end

"""
    find_cool_table(dir::AbstractString; required::Bool = true) -> String | Nothing

Resolve the single Athena++ cooling table in `dir` by globbing `*_cooling.txt`, so callers need
not hard-code a specific table name (`icm_ppl_cooling.txt` vs `icm_schure_cooling.txt` vs …).

Convention: exactly ONE `*_cooling.txt` per job directory.

- Returns the full path to the lone match.
- Errors if `dir` holds MORE THAN ONE `*_cooling.txt` (ambiguous — keep one table per directory),
  or if `dir` is missing / has no match when `required = true` (default).
- Returns `nothing` instead of erroring on a missing dir / no match when `required = false`
  (for callers that treat the table as optional, e.g. scraping its header).
"""
function find_cool_table(dir::AbstractString; required::Bool = true)
    if !isdir(dir)
        required && error("find_cool_table: directory not found: $dir")
        return nothing
    end
    matches = sort!(filter(f -> endswith(f, "_cooling.txt") && isfile(joinpath(dir, f)),
                           readdir(dir)))
    if isempty(matches)
        required && error("find_cool_table: no '*_cooling.txt' table in $dir")
        return nothing
    elseif length(matches) > 1
        error("find_cool_table: $(length(matches)) cooling tables in $dir " *
              "($(join(matches, ", "))). Keep exactly one '*_cooling.txt' per directory.")
    end
    return joinpath(dir, matches[1])
end

"""
    interp_cool_table(T_arr::Vector{Float64}, Q_arr::Vector{Float64}, T_query::Real) -> Float64
    interp_cool_table(table::Dict, T_query::Real; column::String="Lambda")      -> Float64

Log-log interpolation of a cooling-table quantity at a given temperature.
Cooling functions are approximately piecewise power laws, so log–log interpolation
is the natural choice and preserves positivity.

Two forms:
- **3-arg (concrete columns)** — type-stable and allocation-free; call this inside
  hot per-cell loops after hoisting `table["T"]` / `table[column]` out of the loop.
- **Dict wrapper** — convenient for scalar/occasional use; it asserts the two
  columns are `Vector{Float64}` and delegates to the 3-arg method (so it, too, is
  type-stable). Do NOT call the Dict form 10⁹× inside a 1024³ loop — each call
  re-hashes the string keys and routes through the keyword machinery; that was the
  source of the multi-hour runtime / ~10¹⁰-allocation storm at 1024³.

`table` is the Dict from `read_cool_table`; `column` is `"Lambda"` or `"Gamma"`.
"""
function interp_cool_table(T_arr::Vector{Float64}, Q_arr::Vector{Float64}, T_query::Real)
    n = length(T_arr)
    n >= 2 || error("Need at least 2 rows for interpolation")

    # Clamp to table bounds
    T_query <= T_arr[1]   && return Q_arr[1]
    T_query >= T_arr[end] && return Q_arr[end]

    # Locate bracketing interval via binary search
    idx = clamp(searchsortedlast(T_arr, T_query), 1, n - 1)

    # Log-log linear interpolation
    logT1, logT2 = log10(T_arr[idx]), log10(T_arr[idx + 1])
    logQ1, logQ2 = log10(Q_arr[idx]), log10(Q_arr[idx + 1])
    t = (log10(T_query) - logT1) / (logT2 - logT1)
    return 10.0^(logQ1 + t * (logQ2 - logQ1))
end

# Dict convenience wrapper. The `::Vector{Float64}` assertions make the body
# type-stable even though `table::Dict` has an abstract value type — without them
# `table["T"]` infers as `Any` and every arithmetic op below boxes its result.
function interp_cool_table(table::Dict, T_query::Real; column::String = "Lambda")
    return interp_cool_table(table["T"]::Vector{Float64},
                             table[column]::Vector{Float64}, T_query)
end

# Cloudy output parsers (for the Hα post-processing pipeline)
# Cloudy `save ...` files are tab-delimited tables with a single comment header
# line (begins with '#'); column labels may contain internal spaces (e.g.
# "H  1 6562.80A"), so the header is split on TABS while numeric data rows are
# split on whitespace.

"""
    read_cloudy_save(path) -> (colnames::Vector{String}, data::Matrix{Float64})

Generic reader for any Cloudy `save` table (`.ems`, `.ovr`, `.cool`, ...).
Returns the column labels (header split on tabs) and the numeric data as a
`(nrows × ncols)` matrix. Rows with fewer fields than columns, or unparseable
fields (→ `NaN`), are handled defensively.
"""
function read_cloudy_save(path::AbstractString)
    isfile(path) || error("Cloudy save file not found: $path")
    raw  = readlines(path)
    hidx = findfirst(l -> startswith(l, "#"), raw)
    hidx === nothing && error("No '#' header line in $path")

    header   = lstrip(raw[hidx], ['#', ' '])
    colnames = String[strip(c) for c in split(header, '\t') if !isempty(strip(c))]
    ncol     = length(colnames)

    rows = Vector{Float64}[]
    for l in @view raw[hidx+1:end]
        s = strip(l)
        (isempty(s) || startswith(s, "#")) && continue
        flds = split(s)
        length(flds) < ncol && continue
        vals = Vector{Float64}(undef, ncol)
        @inbounds for j in 1:ncol
            v = tryparse(Float64, flds[j])
            vals[j] = v === nothing ? NaN : v
        end
        push!(rows, vals)
    end

    data = isempty(rows) ? Matrix{Float64}(undef, 0, ncol) : permutedims(reduce(hcat, rows))
    return colnames, data
end

"""
    read_cloudy_emissivity(path) -> (depth, lines::Dict, colnames)

Read a `save lines emissivity` file. `depth` is the cumulative depth [cm];
`lines` maps each line label to its per-zone local emissivity [erg cm⁻³ s⁻¹].
"""
function read_cloudy_emissivity(path::AbstractString)
    cols, data = read_cloudy_save(path)
    depth = size(data, 1) == 0 ? Float64[] : data[:, 1]
    lines = Dict{String,Vector{Float64}}()
    for j in 2:length(cols)
        lines[cols[j]] = data[:, j]
    end
    return (depth = depth, lines = lines, colnames = cols)
end

"""
    read_cloudy_overview(path) -> Dict{String,Vector{Float64}}

Read a `save overview` file into a column-name → vector dictionary
(keys include `"depth"`, `"Te"`, `"hden"`, `"eden"`, ionization fractions, …).
"""
function read_cloudy_overview(path::AbstractString)
    cols, data = read_cloudy_save(path)
    d = Dict{String,Vector{Float64}}()
    for j in eachindex(cols)
        d[cols[j]] = size(data, 1) == 0 ? Float64[] : data[:, j]
    end
    return d
end

"""
    cloudy_line(em, key) -> Vector{Float64}

Return the per-zone emissivity of the line whose label contains `key`
(e.g. `"6562.80A"`). `em` is the named tuple from `read_cloudy_emissivity`.
"""
function cloudy_line(em, key::AbstractString)
    for (k, v) in em.lines
        occursin(key, k) && return v
    end
    error("Line matching \"$key\" not found. Available: $(collect(keys(em.lines)))")
end

"""
    integrate_profile(depth, q) -> Float64

Path-integrate a per-zone quantity over depth, `∫ q dl = Σ qᵢ (depthᵢ − depthᵢ₋₁)`
(depth₀ = 0). For a line emissivity this yields the one-sided slab intensity
`I = ∫ j dl` [erg cm⁻² s⁻¹].
"""
function integrate_profile(depth::AbstractVector, q::AbstractVector)
    I = 0.0; prev = 0.0
    @inbounds for i in eachindex(depth)
        I += q[i] * (depth[i] - prev)
        prev = depth[i]
    end
    return I
end

"""
    loglog_interp(xs, ys, x) -> Float64

Log–log linear interpolation of `ys(xs)` at `x`, clamped to the endpoint value
outside `[xs[1], xs[end]]`. `xs` must be sorted ascending and positive.
"""
function loglog_interp(xs::AbstractVector, ys::AbstractVector, x::Real)
    n = length(xs)
    n >= 2 || error("need ≥2 nodes")
    x <= xs[1]   && return float(ys[1])
    x >= xs[end] && return float(ys[end])
    i = clamp(searchsortedlast(xs, x), 1, n - 1)
    lx1, lx2 = log10(xs[i]), log10(xs[i+1])
    ly1, ly2 = log10(ys[i]), log10(ys[i+1])
    t = (log10(x) - lx1) / (lx2 - lx1)
    return 10.0^(ly1 + t * (ly2 - ly1))
end

"""
    read_cloudy_grid(cloudy_dir; ha_key="6562.80A", exclude=("fiducial",))
        -> Vector{NamedTuple}

Read every `<stem>.ems` (+ matching `.ovr`) in `cloudy_dir` and reduce each model
to a row sorted by hydrogen density `n_H`:

  stem, nH [cm⁻³], Te [K], xe (= n_e/n_H), L_slab [cm],
  jbar_Ha = ⟨j_Hα⟩ = I_Hα / L_slab [erg cm⁻³ s⁻¹]   ← the j_Hα(n_H) lookup value,
  I_Ha, I_Hb, I_NII, I_SII, I_OI, I_OIII [erg cm⁻² s⁻¹],
  and the diagnostic ratios NII_Ha, SII_Ha, OI_Ha, OIII_Hb, Ha_Hb.

`exclude` skips stems (default: the fiducial, so the lookup uses only the
uniform grid; pass `exclude=()` to include it).
"""
function read_cloudy_grid(cloudy_dir::AbstractString; ha_key = "6562.80A",
                          exclude = ("fiducial",))
    ems = sort(filter(f -> endswith(f, ".ems"), readdir(cloudy_dir)))
    isempty(ems) && error("No .ems files in $cloudy_dir — run ./run_grid.sh first.")

    models = NamedTuple[]
    for ef in ems
        stem = replace(ef, ".ems" => "")
        any(e -> occursin(e, stem), exclude) && continue
        ovr = joinpath(cloudy_dir, stem * ".ovr")
        isfile(ovr) || (@warn "missing $(stem).ovr; skipping"; continue)

        em = read_cloudy_emissivity(joinpath(cloudy_dir, ef))
        isempty(em.depth) && (@warn "$ef has no data; skipping"; continue)
        ov = read_cloudy_overview(ovr)

        nH = ov["hden"][1]                       # constant density
        Te = haskey(ov, "Te") ? ov["Te"][1] : NaN
        xe = haskey(ov, "eden") ? ov["eden"][1] / nH : NaN
        Lslab = em.depth[end]
        I(key) = integrate_profile(em.depth, cloudy_line(em, key))

        I_Ha   = I(ha_key)
        I_Hb   = I("4861.32A")
        I_NII  = I("6583.45A")
        I_SII  = I("6716.44A") + I("6730.82A")
        I_OI   = I("6300.30A")
        I_OIII = I("5006.84A")

        # Total radiative cooling of the slab (for the Hα-fraction diagnostic).
        I_cool = NaN
        coolp  = joinpath(cloudy_dir, stem * ".cool")
        if isfile(coolp)
            ccols, cdata = read_cloudy_save(coolp)
            cj = findfirst(c -> startswith(c, "Ctot"), ccols)   # "Ctot erg/cm3/s" (not "Adve Ctot")
            cj !== nothing && size(cdata, 1) > 0 && (I_cool = integrate_profile(cdata[:, 1], cdata[:, cj]))
        end

        push!(models, (
            stem = stem, nH = nH, Te = Te, xe = xe, L_slab = Lslab,
            jbar_Ha = I_Ha / Lslab,
            I_Ha = I_Ha, I_Hb = I_Hb, I_NII = I_NII, I_SII = I_SII, I_OI = I_OI, I_OIII = I_OIII,
            I_cool = I_cool, f_Ha = I_Ha / I_cool,
            NII_Ha = I_NII / I_Ha, SII_Ha = I_SII / I_Ha, OI_Ha = I_OI / I_Ha,
            OIII_Hb = I_OIII / I_Hb, Ha_Hb = I_Ha / I_Hb,
        ))
    end
    isempty(models) && error("No usable models parsed from $cloudy_dir.")
    sort!(models, by = m -> m.nH)
    return models
end

"""
    jHalpha_lookup(models) -> Function

Build the `n_H → ⟨j_Hα⟩` lookup (log–log interpolation, clamped at the grid
ends) from the rows returned by [`read_cloudy_grid`](@ref).
"""
function jHalpha_lookup(models)
    nHs   = [m.nH for m in models]
    jbars = [m.jbar_Ha for m in models]
    perm  = sortperm(nHs)
    nHs, jbars = nHs[perm], jbars[perm]
    return nH -> loglog_interp(nHs, jbars, nH)
end