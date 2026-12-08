# Run independently: julia --project=. -t 2 test/test_snapshot_maps.jl
# A tiny uniformly refined fixture exercises the production map route without any
# real 2048³ fields, fiducial volume data, or survey inputs. All writes are temporary.
using Test, HDF5

const MAP_TEST_ROOT = mktempdir()
const MAP_TEST_REPO = normpath(joinpath(@__DIR__, ".."))
ENV["RECON_DATA_ROOT"] = joinpath(MAP_TEST_ROOT, "data")
ENV["APJ_CACHE_DIR"] = joinpath(MAP_TEST_ROOT, "cache")
ENV["APJ_FIG_DIR"] = joinpath(MAP_TEST_ROOT, "figures")
ENV["APJ_PREVIEW_DIR"] = joinpath(MAP_TEST_ROOT, "preview")
include(joinpath(MAP_TEST_REPO, "production", "make_all.jl"))

function write_map_fixture(path, time; rate = 0.1f0)
    nx, mb, nb = 8, 4, 8
    names = ["rho", "press", "Bcc1", "Bcc2", "Bcc3", "ohmic_heating", "viscous_heating"]
    locs = hcat([[i, j, k] for k in 0:1 for j in 0:1 for i in 0:1]...)
    # Reverse storage order; metadata, not storage order, places each block.
    locs = reverse(locs; dims = 2)
    coords = collect(range(-4 + 4/nx, 4 - 4/nx; length = nx))
    fields = zeros(Float32, mb, mb, mb, nb, length(names))
    values = Float32[1, 1, 0.1, 0.2, 0.3, rate, 2rate]
    for b in 1:nb, v in eachindex(names), k in 1:mb, j in 1:mb, i in 1:mb
        fields[i, j, k, b, v] = values[v] * (1 + 0.01f0 * (locs[1,b] * mb + i + locs[3,b] * mb + k))
    end
    h5open(path, "w") do f
        a = attrs(f)
        a["Time"], a["NumCycles"] = time, 42
        a["RootGridSize"], a["MeshBlockSize"] = Int32[4,4,4], Int32[mb,mb,mb]
        a["NumMeshBlocks"], a["MaxLevel"] = nb, 1
        a["DatasetNames"], a["VariableNames"] = ["hydro"], names
        a["NumVariables"] = Int32[length(names)]
        f["Levels"], f["LogicalLocations"] = ones(Int32, nb), locs
        for d in 1:3
            f["x$(d)v"] = hcat([coords[(locs[d,b]*mb+1):((locs[d,b]+1)*mb)] for b in 1:nb]...)
        end
        f["hydro"] = fields
    end
end

@testset "Production latest-midplane routing and cache preservation" begin
    cfg = parse_cli(["--production", "--figs", "snapshot_maps", "--force"])
    @test cfg.run == "1024_eta8e-4"
    @test snapshot_maps_run(cfg) == "2048_eta3e-4"
    @test parse_cli(["--slices-only"]).figs == ["SNAPSHOT_MAPS"]
    @test_throws ErrorException parse_cli(["--slices-only", "--figs", "profiles_volume"])
    @test _slice_peak((2048,2048,2048),16) < 2 * _GB
    @test _read_peak(2048^3,16) > 256 * _GB

    run_name = snapshot_maps_run(cfg)
    dir = joinpath(data_root(), run_name)
    mkpath(dir)
    source = joinpath(MAP_TEST_REPO, "setups")
    write(joinpath(dir, "athinput.fixture"), """
        <job>
        problem_id = fixture
        <output2>
        dt = 1.0
        <mesh>
        nx1 = 4
        nx2 = 4
        nx3 = 4
        x1min = -4.0
        x1max = 4.0
        x2min = -4.0
        x2max = 4.0
        x3min = -4.0
        x3max = 4.0
        <hydro>
        gamma = 1.666666666667
        <cooling>
        start_cooling_time = 1.3
        <problem>
        rho0 = 0.2
        pgas0 = 1.0
        beta = 50.0
        kappa_iso = 1.0e-3
        nu_iso = 5.0e-3
        eta_ohm = 5.0e-3
        dedt_heat_cgs = 0.0
        heat_tcut_frac = 0.0
        heat_tcut_width = 0.01
        dedt = 500.0
        tcorr = 2.1
        """)
    table = "icm_schure_cooling.txt"
    cp(joinpath(source, "cooling_tables", table), joinpath(dir, table))
    write(joinpath(dir, "fixture.hst"), "# Athena++ history data\n# [0]=time [1]=dt\n5.1 0.1\n5.2 0.1\n")
    old_path = joinpath(dir, "fixture.out2.00099.athdf")
    new_path = joinpath(dir, "fixture.out2.00001.athdf")
    write_map_fixture(old_path, 5.1)
    write_map_fixture(new_path, 5.2)

    @test preflight(cfg) # No 1024³ or survey directory is present.
    reduce_all(cfg; force = cfg.force)
    rc = run_cache(run_name)
    @test rc.snaps.index == [1] # Latest time, despite its smaller filename index.
    @test rc.attr["nx1"] == 8
    @test rc.attr["root_nx1"] == 4
    # A history-only refresh keeps the verified refined grid, with or without raw snapshots.
    reduce_history(run_name; force=true)
    @test run_cache(run_name).attr["nx1"] == 8
    @test run_cache(run_name).snaps.index == [1]
    raw_backup = mktempdir()
    for path in (old_path, new_path)
        mv(path, joinpath(raw_backup, basename(path)))
    end
    try
        reduce_history(run_name; force=true)
        @test run_cache(run_name).attr["nx1"] == 8
        @test run_cache(run_name).attr["root_nx1"] == 4
        prior_cache = joinpath(raw_backup, "run.h5")
        mv(run_cache_path(run_name), prior_cache)
        try
            @test history_effective_grid(run_name, run_params(run_name)) == ((4, 4, 4), 0)
        finally
            mv(prior_cache, run_cache_path(run_name))
        end
    finally
        for path in (old_path, new_path)
            mv(joinpath(raw_backup, basename(path)), path)
        end
    end

    s = last_snapshot_cache(run_name)
    @test s.attr["k_mid"] == 4
    @test size(s.slices.ohm) == (8,8)
    @test s.profiles === s.spectra === s.phase === nothing
    @test readdir(CACHE_DIR) == [run_name]
    @test !isfile(snap_cache_path(run_name, 99))

    # The slab path must reproduce the full-volume slice, including the global plane.
    expected = midplane_slices(run_params(run_name), read_hdf5(new_path), cool_table_for(run_name))
    for field in (:x, :y, :rho, :T, :beta, :ohm, :visc, :ratio_tot)
        @test getproperty(s.slices, field) == getproperty(expected, field)
    end

    # A targeted forced refresh must preserve other products and earlier time records.
    p = snap_cache_path(run_name, 1)
    h5open(p, "r+") do f
        f["spectra/sentinel"] = [123.0]
    end
    old = first(probe_snapshots(dir, run_params(run_name)))
    reduce_snapshot(run_name, old, run_params(run_name), cool_table_for(run_name); kinds = (:slices,))
    reduce_run_level(run_name, run_params(run_name), probe_snapshots(dir, run_params(run_name)))
    original = copy(s.slices.ohm)
    write_map_fixture(new_path, 5.2; rate = 0.2f0) # Change only synthetic data.
    reduce_all(cfg; force = false)
    @test last_snapshot_cache(run_name).slices.ohm == original
    reduce_all(cfg; force = true)
    @test last_snapshot_cache(run_name).slices.ohm == 2 .* original
    @test last_snapshot_cache(run_name).spectra.sentinel == [123.0]
    @test run_cache(run_name).snaps.index == [99, 1]
    @test !isfile(p * ".tmp")

    # Renderer entry and builder table both use the selected source.
    outputs = plot_all(cfg)
    @test length(outputs) == 1
    @test isfile(only(outputs))
end
println("Synthetic fixture outputs: ", MAP_TEST_ROOT)
