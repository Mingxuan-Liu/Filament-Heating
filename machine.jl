# Machine detection, data paths, and batch-layout defaults.
# RECON_MACHINE=stampede3|local overrides detection.
# RECON_DATA_ROOT overrides the directory containing run folders.

# Detection
"""
detect_machine() -> Symbol

Return `:stampede3` or `:local`, checking RECON_MACHINE, TACC_SYSTEM,
then the hostname. An invalid explicit override raises an error.
"""
function detect_machine()
    override = lowercase(strip(get(ENV, "RECON_MACHINE", "")))
    if !isempty(override)
        override in ("stampede3", "local") ||
            error("RECON_MACHINE must be \"stampede3\" or \"local\", got \"$override\".")
        return Symbol(override)
    end
    lowercase(strip(get(ENV, "TACC_SYSTEM", ""))) == "stampede3" && return :stampede3
    occursin("stampede3", lowercase(gethostname()))              && return :stampede3
    return :local
end

"""
    MACHINE

The detected machine, resolved once at load. `:stampede3` or `:local`.
"""
const MACHINE = detect_machine()

"""
    on_cluster() -> Bool

True when running on a known HPC system (currently only Stampede3). Prefer this
over `Sys.islinux()` when the question is really "am I on the cluster?" — a
Linux workstation is not.
"""
on_cluster() = MACHINE !== :local

# Where the data lives
"""
scratch_root() -> String

Read SCRATCH, or find an existing `/scratch/<group>/<user>` directory.
Fail if neither resolves; a cluster job must not silently use local data.
Storage policies and account-specific paths are external to this function.
"""
function scratch_root()::String
    env = String(rstrip(strip(get(ENV, "SCRATCH", "")), '/'))
    !isempty(env) && return env

    user = strip(get(ENV, "USER", ""))
    if !isempty(user) && isdir("/scratch")
        for grp in readdir("/scratch"; join = true, sort = true)
            cand = joinpath(grp, user)
            isdir(cand) && return cand
        end
    end
    error("""
          On Stampede3 but cannot locate \$SCRATCH.
            \$SCRATCH  = $(get(ENV, "SCRATCH", "<unset>"))
            \$USER     = $(isempty(user) ? "<unset>" : user)
          Set SCRATCH (or RECON_DATA_ROOT) and rerun.
          """)
end

"""
    data_root() -> String

The directory that CONTAINS the run folders — the one place a path to data is
formed. `RECON_DATA_ROOT` overrides it; otherwise it is `\$SCRATCH` on
Stampede3 and `../Data` locally.
"""
function data_root()::String
    override = String(rstrip(strip(get(ENV, "RECON_DATA_ROOT", "")), '/'))
    !isempty(override) && return override
    MACHINE === :stampede3 && return scratch_root()
    return joinpath("..", "Data")
end

"""
    data_roots() -> Vector{String}

Vector form of [`data_root`](@ref); forward-compatible with a machine that
splits runs across more than one filesystem.
"""
data_roots() = [data_root()]

# Stampede3 batch facts (scripts/make_sbatch.jl)
"""
    SLURM_ACCOUNT

Legacy default charge account for generated batch scripts, also still used by
`scripts/compare.sh`. Production analysis uses `TG-PHY260428`: pass that account
explicitly to the generator. `scripts/overview.sh` and `apj_figures.sbatch` already
use the production-analysis allocation. See the workspace allocation table.
"""
const SLURM_ACCOUNT = "TG-PHY240116"

"""
SLURM_PARTITIONS

Historical resource defaults used by the batch helper. These are not live
queue limits; verify current site policy and allocation access before submission.
"""
const SLURM_PARTITIONS = Dict(
    "skx-dev" => (cores = 48,  mem_gb = 192, usable_gb = 180, max_hours = 2,
                  dev = true,
                  note = "2x Xeon Platinum 8160, 192 GB DDR4; development queue"),
    "skx"     => (cores = 48,  mem_gb = 192, usable_gb = 180, max_hours = 48,
                  dev = false,
                  note = "2x Xeon Platinum 8160, 192 GB DDR4"),
    "spr"     => (cores = 112, mem_gb = 128, usable_gb = 118, max_hours = 48,
                  dev = false,
                  note = "2x Xeon CPU Max 9480, 128 GB HBM2e (no DDR)"),
    "icx"     => (cores = 80,  mem_gb = 256, usable_gb = 240, max_hours = 48,
                  dev = false,
                  note = "2x Xeon Platinum 8380, 256 GB DDR4"),
)

"""
partition_for(n::Integer) -> String

Return the legacy grid-size queue suggestion. This heuristic does not validate
working memory, current queue limits, or access to a particular node type.
"""
partition_for(n::Integer) = n <= 256 ? "skx-dev" : n <= 512 ? "spr" : "icx"

# Reporting
"""
    machine_summary() -> String

One line naming the detected machine and the data root, for a script banner.
"""
function machine_summary()
    root = try
        data_root()
    catch err
        "UNRESOLVED ($(sprint(showerror, err) |> s -> first(split(s, '\n'))))"
    end
    label = MACHINE === :stampede3 ? "Stampede3 (TACC)" : "local ($(gethostname()))"
    return "Machine: $label   data root: $root"
end
