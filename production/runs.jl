# Run selections, measured convergence tables, cache paths, and command-line options.
# Read physical parameters from each run’s own input deck.

include(joinpath(@__DIR__, "apj_style.jl"))   # → evolution.jl → field_deriver/parameters/file_reader/machine

# Guard constants and memoized metadata against repeated includes.
if !@isdefined(_RUNS_LOADED)
const _RUNS_LOADED = true

"""Small development run used when --production is absent."""
const TEST_RUN = "256_eta5e-3_kappa0"

"""Fiducial 1024³ run for temperature profiles and thermal-budget figures.
Snapshot maps use SNAPSHOT_MAPS_RUN. This is distinct from similarly named noheat runs."""
const PRODUCTION_RUN = "1024_eta8e-4"

"""Latest midplane for production snapshot_maps.pdf; only slices are reduced for this run."""
const SNAPSHOT_MAPS_RUN = "2048_eta3e-4"

snapshot_maps_run(cfg) = cfg.production ? SNAPSHOT_MAPS_RUN : cfg.run
snapshot_maps_only(cfg) = !isempty(cfg.figs) && all(==("SNAPSHOT_MAPS"), cfg.figs)
includes_snapshot_maps(cfg) = isempty(cfg.figs) || "SNAPSHOT_MAPS" in cfg.figs

is_production_run_defined() = PRODUCTION_RUN != "1024_TBD"

"""Frozen history-derived heating measurements, already divided by driving power.
The *_ha fields use the inclusive 8000–30000 K window; *_err values are ±3σ
temporal scatter, with totals summed sample by sample. Fresh runs use elapsed
time ≥2 eddy times; restart records use their final two thirds.
Rows were transcribed from compare_spectrum.jl reports. Effective 2048³ is
recorded uniform refinement, not a resolution inferred from history alone."""
const CONVERGENCE_RUNS = [
    # 128³ survey.
    (N = 128,
     source = "compare_spectrum.jl dissipation table, .hst time average over (t−t₀)/t_eddy ∈ [2.00, 4.74], ~578 samples",
     err_nsigma = 3,             # the table quotes ±3σ; conv_sigma divides it back to 1σ
     eta      = [1.0e-04, 3.0e-04, 6.0e-04, 1.0e-03, 1.5e-03, 2.5e-03, 5.0e-03, 8.0e-03, 1.0e-02, 1.3e-02],
     ohm      = [0.0088, 0.0254, 0.0493, 0.0782, 0.1083, 0.1618, 0.2499, 0.3078, 0.3231, 0.3406],
     ohm_err  = [0.0014, 0.0045, 0.0076, 0.0132, 0.0219, 0.0360, 0.0543, 0.0814, 0.0966, 0.1047],
     visc     = [0.0211, 0.0603, 0.1114, 0.1741, 0.2389, 0.3421, 0.4995, 0.6181, 0.6649, 0.7395],
     visc_err = [0.0030, 0.0097, 0.0183, 0.0298, 0.0399, 0.0633, 0.1028, 0.1499, 0.1654, 0.1401],
     tot      = [0.0299, 0.0857, 0.1606, 0.2523, 0.3471, 0.5038, 0.7494, 0.9259, 0.9880, 1.0801],
     tot_err  = [0.0041, 0.0139, 0.0247, 0.0422, 0.0598, 0.0954, 0.1498, 0.2099, 0.2365, 0.1933],
     ohm_ha   = [0.0050, 0.0146, 0.0283, 0.0452, 0.0624, 0.0925, 0.1396, 0.1653, 0.1708, 0.1752],
     ohm_ha_err = [0.0011, 0.0034, 0.0066, 0.0103, 0.0183, 0.0281, 0.0474, 0.0680, 0.0777, 0.0834],
     visc_ha  = [0.0177, 0.0506, 0.0937, 0.1467, 0.2017, 0.2881, 0.4165, 0.5073, 0.5395, 0.5989],
     visc_ha_err = [0.0030, 0.0095, 0.0184, 0.0289, 0.0396, 0.0630, 0.1058, 0.1410, 0.1557, 0.1397],
     tot_ha   = [0.0227, 0.0653, 0.1220, 0.1919, 0.2640, 0.3806, 0.5561, 0.6726, 0.7103, 0.7741],
     tot_ha_err = [0.0040, 0.0127, 0.0244, 0.0388, 0.0566, 0.0892, 0.1487, 0.1965, 0.2221, 0.1924]),

    # 256³ survey.
    (N = 256,
     source = "compare_spectrum.jl dissipation table, .hst time average over (t−t₀)/t_eddy ∈ [2.00, 4.74], ~578 samples",
     err_nsigma = 3,             # the table quotes ±3σ; conv_sigma divides it back to 1σ
     eta      = [1.0e-04, 3.0e-04, 6.0e-04, 1.0e-03, 1.5e-03, 2.0e-03, 3.0e-03, 5.0e-03],
     ohm      = [0.0204, 0.0577, 0.1063, 0.1621, 0.2160, 0.2535, 0.3125, 0.3654],
     ohm_err  = [0.0026, 0.0077, 0.0153, 0.0205, 0.0294, 0.0466, 0.0630, 0.0989],
     visc     = [0.0449, 0.1226, 0.2161, 0.3176, 0.4011, 0.4664, 0.5542, 0.6529],
     visc_err = [0.0048, 0.0133, 0.0195, 0.0279, 0.0507, 0.0658, 0.0703, 0.1102],
     tot      = [0.0653, 0.1803, 0.3224, 0.4798, 0.6172, 0.7199, 0.8667, 1.0183],
     tot_err  = [0.0069, 0.0200, 0.0306, 0.0440, 0.0732, 0.1049, 0.1264, 0.1970],
     ohm_ha   = [0.0112, 0.0318, 0.0589, 0.0894, 0.1180, 0.1381, 0.1670, 0.1842],
     ohm_ha_err = [0.0019, 0.0063, 0.0118, 0.0183, 0.0262, 0.0371, 0.0499, 0.0727],
     visc_ha  = [0.0366, 0.1003, 0.1775, 0.2621, 0.3303, 0.3838, 0.4535, 0.5248],
     visc_ha_err = [0.0046, 0.0131, 0.0198, 0.0310, 0.0540, 0.0697, 0.0786, 0.1144],
     tot_ha   = [0.0478, 0.1321, 0.2364, 0.3514, 0.4483, 0.5220, 0.6205, 0.7090],
     tot_ha_err = [0.0062, 0.0189, 0.0294, 0.0466, 0.0763, 0.1020, 0.1243, 0.1799]),

    # 512³ survey.
    (N = 512,
     source = "compare_spectrum.jl dissipation table, .hst time average over (t−t₀)/t_eddy ∈ [2.00, 4.74], ~578 samples",
     err_nsigma = 3,             # the table quotes ±3σ; conv_sigma divides it back to 1σ
     eta      = [1.0e-04, 3.0e-04, 4.0e-04, 6.0e-04, 1.0e-03, 1.5e-03, 2.0e-03, 3.0e-03],
     ohm      = [0.0482, 0.1269, 0.1600, 0.2138, 0.2897, 0.3465, 0.3932, 0.4225],
     ohm_err  = [0.0039, 0.0113, 0.0182, 0.0221, 0.0373, 0.0566, 0.0644, 0.0896],
     visc     = [0.1074, 0.2687, 0.3285, 0.4148, 0.5264, 0.5897, 0.6416, 0.6803],
     visc_err = [0.0063, 0.0174, 0.0219, 0.0317, 0.0482, 0.0699, 0.0853, 0.0844],
     tot      = [0.1555, 0.3956, 0.4885, 0.6287, 0.8161, 0.9362, 1.0348, 1.1028],
     tot_err  = [0.0079, 0.0217, 0.0341, 0.0472, 0.0808, 0.1199, 0.1442, 0.1641],
     ohm_ha   = [0.0253, 0.0670, 0.0846, 0.1130, 0.1497, 0.1755, 0.1933, 0.1967],
     ohm_ha_err = [0.0038, 0.0115, 0.0155, 0.0205, 0.0316, 0.0464, 0.0513, 0.0665],
     visc_ha  = [0.0855, 0.2162, 0.2646, 0.3345, 0.4223, 0.4694, 0.5063, 0.5286],
     visc_ha_err = [0.0050, 0.0146, 0.0191, 0.0297, 0.0520, 0.0760, 0.0880, 0.0876],
     tot_ha   = [0.1108, 0.2832, 0.3492, 0.4474, 0.5720, 0.6449, 0.6997, 0.7252],
     tot_ha_err = [0.0073, 0.0215, 0.0304, 0.0454, 0.0804, 0.1185, 0.1362, 0.1473]),

    # Transcribed from the three-run 1024³ history comparison.
    # Errors are ±3σ temporal scatter of sample-wise channel sums.
    (N = 1024,
     source = "compare_spectrum.jl --history-only --mode=eta; 2026-09-20; " *
              "restart: last 2/3; fresh: elapsed t/t_eddy ≥ 2; see per-point windows",
     run_names = ["1024_eta1.6e-4", "1024_eta3e-4", "1024_eta8e-4"],
     restarted = [true, true, false],
     window_rule = [:last_frac, :last_frac, :spinup],
     window_code = [(5.37000, 6.06000), (5.36001, 6.06000), (4.23000, 5.00000)],
     samples = [70, 71, 78],
     err_nsigma = 3,
     eta      = [1.6e-4, 3.0e-4, 8.0e-4],
     ohm      = [0.1485, 0.2362, 0.4285],
     ohm_err  = [0.0167, 0.0218, 0.0139],
     visc     = [0.3511, 0.5145, 0.7181],
     visc_err = [0.0367, 0.0468, 0.0176],
     tot      = [0.4996, 0.7507, 1.1466],
     tot_err  = [0.0532, 0.0685, 0.0177],
     ohm_ha   = [0.0728, 0.1155, 0.2146],
     ohm_ha_err = [0.0096, 0.0125, 0.0184],
     visc_ha  = [0.2736, 0.4035, 0.5693],
     visc_ha_err = [0.0343, 0.0431, 0.0127],
     tot_ha   = [0.3464, 0.5191, 0.7839],
     tot_ha_err = [0.0439, 0.0556, 0.0211]),

    # Transcribed from the 2048_eta3e-4 history comparison.
    # Effective 2048³ is the recorded uniform refinement of a 1024³ root grid;
    # history-only input parsing returns the root dimensions.
    (N = 2048,
     source = "compare_spectrum.jl --history-only --mode=eta; 2026-09-27; " *
              "restart: last 2/3; effective 2048³ from owner-confirmed refinement",
     run_names = ["2048_eta3e-4"],
     restarted = [true],
     window_rule = [:last_frac],
     window_code = [(5.09500, 5.26000)],
     samples = [34],
     err_nsigma = 3,
     eta      = [3.0e-4],
     ohm      = [0.3385],
     ohm_err  = [0.0140],
     visc     = [0.6623],
     visc_err = [0.0388],
     tot      = [1.0008],
     tot_err  = [0.0266],
     ohm_ha   = [0.1573],
     ohm_ha_err = [0.0045],
     visc_ha  = [0.4993],
     visc_ha_err = [0.0403],
     tot_ha   = [0.6566],
     tot_ha_err = [0.0362]),
]

# Fresh/restart status is recorded per run, independently of resolution.
conv_restarted(run) = hasproperty(run, :restarted) ? run.restarted : falses(length(run.eta))


"""Fraction of matched time-averaged total heating deposited in the Hα window."""
function conv_window_fraction(run)
    n = length(run.eta)
    length(run.tot) == length(run.tot_ha) == n ||
        throw(DimensionMismatch("convergence η, total, and Hα-window arrays must have equal lengths"))
    if hasproperty(run, :restarted)
        length(run.restarted) == n ||
            throw(DimensionMismatch("restart provenance must match the convergence points"))
    end
    chi = Vector{Float64}(undef, n)
    for i in eachindex(run.eta, run.tot, run.tot_ha)
        total, window = Float64(run.tot[i]), Float64(run.tot_ha[i])
        isfinite(total) && total > 0 ||
            throw(DomainError(total, "χ_win requires finite, positive total heating at point $i"))
        fraction = window / total
        isfinite(fraction) && 0 <= fraction <= 1 ||
            throw(DomainError(fraction, "χ_win must be a finite fraction in [0, 1] at point $i"))
        chi[i] = fraction
    end
    return chi
end

"""Check that channel means sum to each total within transcription precision."""
function check_convergence_table(runs = CONVERGENCE_RUNS; tol = 2.5e-4)
    for run in runs, (o, v, t) in ((:ohm, :visc, :tot), (:ohm_ha, :visc_ha, :tot_ha))
        a, b, c = getfield(run, o), getfield(run, v), getfield(run, t)
        for i in eachindex(run.eta)
            abs(a[i] + b[i] - c[i]) <= tol ||
                @warn "CONVERGENCE_RUNS $(run.N)³ η = $(run.eta[i]): $(o) + $(v) = " *
                      "$(a[i] + b[i]) but $(t) = $(c[i]) — check the transcription."
        end
    end
    return nothing
end
check_convergence_table()

"""Displayed error bars in units of temporal sample standard deviation."""
const DISS_ERR_NSIGMA = 3

"""Fallback relative scatter for unmeasured tables; unused by all current rows.
Renderers flag any row using this placeholder."""
const PLACEHOLDER_REL_SIGMA = 0.03

"""Return a channel’s 1σ temporal scatter and whether it is measured.
Prefer *_sd, otherwise divide *_err by err_nsigma; flag any fallback estimate."""
function conv_sigma(run, field::Symbol)
    vals = Float64.(getfield(run, field))
    sdk, erk = Symbol(field, :_sd), Symbol(field, :_err)
    hasproperty(run, sdk) && return (Float64.(getfield(run, sdk)), true)
    hasproperty(run, erk) && return (Float64.(getfield(run, erk)) ./ run.err_nsigma, true)
    return (PLACEHOLDER_REL_SIGMA .* vals, false)
end

"""The nine-member 512³ diffusivity survey, including the ideal control.
Use each run’s own input metadata; malformed historical noheat runs are excluded."""
const SPECTRA_RUNS = ["512_eta3e-3", "512_eta2e-3", "512_eta1.5e-3", "512_eta1e-3",
                      "512_eta6e-4", "512_eta4e-4", "512_eta3e-4", "512_eta1e-4",
                      "512_ideal"]

"""The same 512³ survey, ordered ideal first and then by increasing diffusivity."""
const HISTORY_RUNS = ["512_ideal", "512_eta1e-4", "512_eta3e-4", "512_eta4e-4", "512_eta6e-4",
                      "512_eta1e-3", "512_eta1.5e-3", "512_eta2e-3", "512_eta3e-3"]

"""Additional histories used by the convergence table and Hα fraction scatter.
Missing supplementary histories warn, including in production mode."""
const CONV_HISTORY_RUNS = ["128_eta1.3e-2", "256_eta5e-3",
                           "1024_eta1.6e-4", "1024_eta3e-4"]

"""Find 512³ ideal/diffusivity directories outside the configured history survey."""
function unlisted_history_runs()
    root = data_root()
    isdir(root) || return String[]
    pat = r"^512_(ideal|eta[0-9.]+e-?[0-9]+)$"
    return sort!([n for n in readdir(root) if occursin(pat, n) && !(n in HISTORY_RUNS)])
end

"""Fresh-run history averaging threshold in elapsed eddy times.
Restart histories instead use the final two thirds of their own recorded interval.
This selection does not establish stationarity of every diagnostic."""
const SAT_T_EDDY = 2.0

"""Match compare_spectrum.jl's fresh/restart window using absolute t/t_eddy."""
function conv_history_window(t::AbstractVector)
    isempty(t) && error("Empty convergence history")
    elapsed = Float64.(t) .- minimum(t)
    restarted = minimum(t) > 0.05
    start = restarted ? maximum(elapsed) - (2 / 3) * maximum(elapsed) : SAT_T_EDDY
    w = findall(>=(start), elapsed)
    length(w) > 1 || error("History has fewer than two samples in its averaging window")
    return (; w, restarted, rule = restarted ? :last_frac : :spinup,
             elapsed_lo = start, elapsed_hi = maximum(elapsed))
end

"""Maximum number of snapshots in the profile-evolution sequence."""
const N_SNAPSHOTS = 4

# Profile evolution begins at one eddy time; history averages use separate rules.
const PROFILE_START_T_EDDY = 1.0

"""Select up to n snapshots from PROFILE_START_T_EDDY through the latest saved time.
Return actual filenames, indices, code times, and eddy times."""
function production_snapshots(run_name::AbstractString; n::Integer = N_SNAPSHOTS)
    job_dir = resolve_job_dir(run_name)
    params  = run_params(run_name)
    snaps   = probe_snapshots(job_dir, params)
    evolved = filter(s -> s.t_eddy >= PROFILE_START_T_EDDY, snaps)
    isempty(evolved) && error("production_snapshots($run_name): no snapshots at or after " *
                              "$PROFILE_START_T_EDDY eddy turnover times in $job_dir.")
    t_lo, t_hi = PROFILE_START_T_EDDY, last(evolved).t_eddy
    length(evolved) <= n && return evolved
    return select_snapshots(evolved, t_lo, t_hi; n = n, method = :linear)
end

"""Locate the run’s input deck."""
function athinput_path(run_name::AbstractString)
    job_dir = resolve_job_dir(run_name)
    isdir(job_dir) || error("athinput_path: run directory not found: $job_dir")
    cands = sort!(filter(f -> startswith(f, "athinput."), readdir(job_dir)))
    isempty(cands) && error("athinput_path: no athinput.* in $job_dir")
    length(cands) > 1 && @warn "$(length(cands)) athinput files in $job_dir; using $(cands[1])"
    return joinpath(job_dir, cands[1])
end

const _PARAMS_CACHE = Dict{String,Any}()

"""Read and memoize physical parameters and units from the run’s own deck."""
function run_params(run_name::AbstractString)
    get!(_PARAMS_CACHE, String(run_name)) do
        SimulationParameters(athinput_path(run_name))
    end
end

"""Read nominal heating amplitude, cutoff, width, and driving power from the deck.
A nonpositive cutoff disables the taper; missing optional entries use maintained defaults."""
function heat_params(run_name::AbstractString)
    prob = get(read_athinput(athinput_path(run_name)), "problem", Dict{String,Any}())
    getf(k, d) = haskey(prob, k) ? Float64(prob[k]) : d
    return (dedt_heat_cgs = getf("dedt_heat_cgs", NaN),
            tcut_frac     = getf("heat_tcut_frac", 0.0),
            tcut_width    = max(getf("heat_tcut_width", 0.01), 1.0e-12),
            dedt          = getf("dedt", NaN))
end

"""Evaluate the prescribed tanh temperature taper; return unity when disabled."""
heating_taper(T_over_T0::Real, hp) =
    hp.tcut_frac <= 0 ? 1.0 : 0.5 * (1 - tanh((hp.tcut_frac - T_over_T0) / hp.tcut_width))

"""Inclusive gas-temperature selection in kelvin, matching the maintained pgen defaults."""
const HALPHA_T_WINDOW_K = (8.0e3, 3.0e4)

"""Read and memoize the cooling table in the selected run directory."""
const _COOL_CACHE = Dict{String,Any}()
cool_table_for(run_name::AbstractString) =
    get!(_COOL_CACHE, String(run_name)) do
        read_cool_table(find_cool_table(resolve_job_dir(run_name)))
    end

"""Require an input deck and at least one snapshot in the run directory."""
function run_available(run_name::AbstractString)
    d = try resolve_job_dir(run_name) catch; return false end
    isdir(d) || return false
    files = readdir(d)
    any(endswith(".athdf"), files) && any(startswith("athinput."), files)
end

"""Require an input deck and history file for history-only reduction."""
function history_available(run_name::AbstractString)
    d = try resolve_job_dir(run_name) catch; return false end
    isdir(d) || return false
    files = readdir(d)
    any(endswith(".hst"), files) && any(startswith("athinput."), files)
end

"""Resolve requested runs; missing inputs warn in test mode and fail in production mode."""
function resolve_runs(names; production::Bool = false)
    ok, missing_runs = String[], String[]
    for n in names
        run_available(n) ? push!(ok, String(n)) : push!(missing_runs, String(n))
    end
    if !isempty(missing_runs)
        msg = "run(s) not found under $(data_root()): " * join(missing_runs, ", ")
        production ? error("PRODUCTION mode: " * msg) : @warn "SKIPPING — " * msg
    end
    return ok
end

run_cache_dir(run_name::AbstractString) = joinpath(CACHE_DIR, String(run_name))
snap_cache_path(run_name::AbstractString, index::Integer) =
    joinpath(run_cache_dir(run_name), @sprintf("snap%05d.h5", index))
run_cache_path(run_name::AbstractString) = joinpath(run_cache_dir(run_name), "run.h5")

"""Version of the run/snapshot cache layout."""
const CACHE_SCHEMA_VERSION = 1

"""
    parse_cli(args = ARGS) → (; run, production, stage, figs, slices_only)

    --run NAME      reduce/plot this run              (default: TEST_RUN)
    --production    use PRODUCTION_RUN, and turn every "skip with a warning"
                    into an error
    --stage S       preflight | reduce | plot | all               (default: all)
    --figs NAME,... restrict to these figures by NAME (default: standard paper figures);
                    names are the PDF basenames, e.g. profiles_volume
    --force         re-reduce even when a complete cache file already exists
    --slices-only   reduce ONLY the mid-plane slices (see --help)
    --no-verify     skip the mechanical checks after plotting
"""
function parse_cli(args = ARGS)
    run         = TEST_RUN
    production  = false
    stage       = :all
    figs        = String[]
    slices_only = false
    force       = false
    verify      = true
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--production"
            production = true
        elseif a == "--slices-only"
            slices_only = true
        elseif a == "--force"
            force = true
        elseif a == "--no-verify"
            verify = false
        elseif a == "--run"
            i += 1; i <= length(args) || error("--run needs a value"); run = args[i]
        elseif a == "--stage"
            i += 1; i <= length(args) || error("--stage needs a value")
            stage = Symbol(args[i])
            stage in (:preflight, :reduce, :plot, :all) ||
                error("--stage must be preflight|reduce|plot|all, got $(args[i])")
        elseif a == "--figs"
            i += 1; i <= length(args) || error("--figs needs a value")
            figs = uppercase.(strip.(split(args[i], ",")))
        elseif a in ("-h", "--help")
            println("""
                    usage: julia --project=. -t auto production/<script>.jl [options]
                      --run NAME     run directory name        (default: $TEST_RUN)
                      --production   use $PRODUCTION_RUN ($SNAPSHOT_MAPS_RUN for maps)
                                     and fail on any missing input
                      --stage S      preflight | reduce | plot | all       (default: all)
                      --figs LIST    figure names, comma separated (default: all)
                      --force        re-reduce even when a complete cache file exists
                      --no-verify    skip tools/verify_figures.sh after plotting
                      --slices-only  reduce ONLY the mid-plane slices the snapshot-map
                                     figure needs. Reads one HDF5 hyperslab per MeshBlock
                                     touching that plane instead of the whole cube, so the
                                     reduction needs roughly 2 GB at 2048³ rather than
                                     the full cube's terabyte-scale allocation.
                                     Use this for the uniformly refined production run.
                    """)
            exit(0)
        else
            error("unknown argument: $a  (try --help)")
        end
        i += 1
    end
    if production
        is_production_run_defined() ||
            error("--production given but PRODUCTION_RUN is still the placeholder " *
                  "\"$PRODUCTION_RUN\" — set it in production/runs.jl (§13.1).")
        # Production selection takes precedence over --run regardless of argument order.
        run == TEST_RUN ||
            @warn "--production overrides --run \"$run\" — building PRODUCTION_RUN = \"$PRODUCTION_RUN\""
        run = PRODUCTION_RUN
    end
    if slices_only
        isempty(figs) || all(==("SNAPSHOT_MAPS"), figs) ||
            error("--slices-only supports only --figs snapshot_maps.")
        figs = ["SNAPSHOT_MAPS"]
    end
    return (run = run, production = production, stage = stage, figs = figs,
            slices_only = slices_only, force = force, verify = verify)
end

"""Print selected machine, data root, run, and output location."""
function banner(cfg)
    println("─"^78)
    println(machine_summary())
    println("Run: $(cfg.run)   ($(cfg.production ? "PRODUCTION" : "test") mode)")
    println("Cache: $(run_cache_dir(cfg.run))")
    includes_snapshot_maps(cfg) && println("Snapshot maps: $(snapshot_maps_run(cfg)) (latest midplane)")
    println("Figures → $FIG_DIR")
    println("─"^78)
    flush(stdout)
end

end # _RUNS_LOADED
