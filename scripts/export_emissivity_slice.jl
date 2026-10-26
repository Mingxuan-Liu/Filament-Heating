# Export intrinsic emissivities on the native x1-x2 midplane.
# julia --startup-file=no --project=. -t 2 scripts/export_emissivity_slice.jl [RUN] [INDEX] [OUT_DIR]
using HDF5, SHA, Printf
const REPO = normpath(joinpath(@__DIR__, ".."))
include(joinpath(REPO, "emission_maps.jl"))

function main(args = ARGS)
    job = isempty(args) ? "512_eta2e-3" : args[1]
    jd = resolve_job_dir(job)
    decks = filter(f -> startswith(f, "athinput"), readdir(jd))
    length(decks) == 1 || error("Expected one input deck")
    deck = joinpath(jd, only(decks))
    p = SimulationParameters(deck)
    snaps = probe_snapshots(jd, p)
    s = length(args) < 2 ? last(snaps) : only(filter(s -> s.index == parse(Int, args[2]), snaps))
    path = joinpath(jd, s.file)
    cfg = load_emission_config()
    tables = load_emission_tables(cfg; prescription = "schure_fi", job_dir = jd, repo = REPO)
    data = read_hdf5_midplane(path)
    rho = dropdims(data["rho"]; dims = 3)
    press = dropdims(data["press"]; dims = 3)
    T = Float64.(press) ./ Float64.(rho) .* p.units.temp_cgs
    ha = emissivity(rho, press, tables.halpha, p; column = "gamma_total")
    xr = emissivity(rho, press, tables.xray, p; column = "Lambda_band")
    all(isfinite, T) && all(>(0), T) || error("Invalid temperature")
    all(isfinite, ha) && all(>=(0), ha) || error("Invalid Halpha emissivity")
    all(isfinite, xr) && all(>=(0), xr) || error("Invalid X-ray emissivity")
    out = length(args) >= 3 ? abspath(args[3]) : joinpath(REPO, cfg["output"]["root"], job, "slices")
    mkpath(out)
    dest = joinpath(out, @sprintf("emissivity_midplane_schure_fi_%05d.h5", s.index))
    kpc = p.units.length_cgs / 3.086e21
    h5open(dest * ".partial", "w") do f
        f["x_kpc"] = data["x1"] .* kpc
        f["y_kpc"] = data["x2"] .* kpc
        f["rho_code"] = rho; f["press_code"] = press
        f["temperature_K"] = T
        f["halpha_erg_cm3_s"] = ha; f["xray_erg_cm3_s"] = xr
        a = HDF5.attributes(f)
        for (key, value) in Dict(
            "job" => job, "snapshot_index" => s.index, "snapshot_file" => s.file,
            "snapshot_path" => abspath(path), "snapshot_bytes" => filesize(path),
            "time_code" => s.t_code, "time_eddy" => s.t_eddy,
            "config_hash" => cfg.hash, "prescription" => "schure_fi",
            "slice_axis" => "x3", "slice_index_julia" => data["k_mid_global"],
            "slice_coordinate_kpc" => data["x3"][data["k_mid_global"]] * kpc,
            "dx_pc" => p.dx1 * p.units.length_cgs / 3.086e18,
            "temp_unit_K" => p.units.temp_cgs, "n_unit_cm3" => p.units.n_cgs,
            "T_cold_cut_K" => cfg["interface3d"]["T_cold_cut"],
            "stretch_dex" => cfg["interface3d"]["rgb_log_stretch_dex"],
            "percentile_hi" => cfg["interface3d"]["rgb_percentile_hi"],
            "emissivity_units" => "erg cm^-3 s^-1", "array_axes_julia" => "x,y",
            "array_axes_h5py" => "y,x", "smoothing" => "none",
            "halpha_table_sha256" => open(io -> bytes2hex(sha256(io)), tables.halpha.path),
            "xray_table_sha256" => open(io -> bytes2hex(sha256(io)), tables.xray.path),
            "exporter_sha256" => open(io -> bytes2hex(sha256(io)), @__FILE__),
            "emissivity_kernel_sha256" => open(io -> bytes2hex(sha256(io)), joinpath(REPO,"emissivity.jl")),
            "table_caveat" => "Emissivity coefficients clamp below 10000 K.")
            a[key] = value
        end
    end
    mv(dest * ".partial", dest; force = true)
    println(dest)
    @printf("Native plane %s, x3 = %.8f kpc; Halpha range %.6e to %.6e; Xray range %.6e to %.6e\n",
            string(size(T)), data["x3"][data["k_mid_global"]] * kpc,
            extrema(ha)..., extrema(xr)...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
