# Render the immutable Figure 11 archive; this is not a reduction or resume path.
include(joinpath(@__DIR__, "..", "production", "temperature_energetics.jl"))

const PAPER_ENERGETICS_SHA256 = "37299a7ded12ed1378996399d4de65596db7bcee814b7c6ec6ccccde10994e8b"
const PAPER_ENERGETICS_SOURCE_SHA256 = "a6214b6780369b4ce1fb1f38e114f60f634182cc062eaf0ed1913719bf99f48d"

function paper_energetics_cache(path)
    te_sha(path) == PAPER_ENERGETICS_SHA256 || error("Not the archived Figure 11 cache: checksum mismatch")
    cache = h5open(te_read_tree, path, "r")
    m = cache["metadata"]
    m["schema"] == TE_CACHE_SCHEMA || error("Unexpected archive schema")
    m["run"] == "1024_eta8e-4" && m["snapshot"] == 50 && m["time"] == 5.0 ||
        error("Unexpected archived run or state")
    m["code_sha256"] == PAPER_ENERGETICS_SOURCE_SHA256 || error("Unexpected archived source identity")
    cache["validation"]["history"]["status"] == "pass" || error("Archive history validation failed")
    return cache
end

function render_paper_energetics(args=ARGS)
    length(args) <= 1 || error("Usage: julia --project=. scripts/render_paper_energetics.jl [archive.h5]")
    path = isempty(args) ? joinpath(REPO_ROOT, "reference", "temperature_energetics", "00050.h5") : only(args)
    cache = paper_energetics_cache(path)
    println("Rendering the checksummed paper archive: 1024_eta8e-4, snapshot 00050, time 5.0.")
    println("No raw inputs are opened and no reduction cache is modified.")
    pdf = plot_temperature_energetics(cache)
    write_temperature_energetics_measurements([cache], "1024_eta8e-4")
    return pdf
end

abspath(PROGRAM_FILE) == (@__FILE__) && render_paper_energetics()
