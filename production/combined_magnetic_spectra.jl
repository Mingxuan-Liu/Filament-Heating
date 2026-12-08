# Two panels from the native shell caches used for the standalone spectra.
if !@isdefined(cached_resolution_series)
    include(joinpath(@__DIR__, "resolution_magnetic_spectra.jl"))
end

function make_combined_magnetic_spectra(cache_dir=joinpath(CACHE_DIR, "highres_magnetic_spectra");
                                        fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR,
                                        estimator_hash=magnetic_estimator_hash())
    scan = spectra_series(SPECTRA_RUNS; production=true)
    occursin(r"^[0-9a-f]{64}$", estimator_hash) || error("Expected a 64-character SHA256 estimator digest")
    estimator = estimator_hash
    resolution = [cached_resolution_series(cache_dir, run, estimator) for run in RESOLUTION_SPECTRUM_RUNS]
    scan_colors = series_colors(length(scan))
    res_colors = [resolution_style(s.nx1).color for s in resolution]

    with_theme(APJ_THEME) do
        pw = COL_W - 44
        ph = 0.76pw
        fig = apj_figure(:single; height=2ph + 44)
        gl = fig[1, 1] = GridLayout()
        axs = [Axis(gl[i, 1]; width=pw, height=ph, ylabel=LBL.Mk, loglog()...) for i in 1:2]
        top, bottom = axs
        linkxaxes!(top, bottom)
        for ax in axs
            limits!(ax, HIGH_RES_SPECTRA_KN..., LIMITS.Mk...)
        end
        hidexdecorations!(top; ticks=false, minorticks=false, grid=false)
        bottom.xlabel = LBL.k
        rowgap!(gl, 9)

        spectrum_scan_panel!(top, scan, scan_colors, :Mk)
        res_lines = reverse(magnetic_spectrum_lines!(bottom, resolution, res_colors))
        axislegend(bottom, res_lines, [c.label[] for c in res_lines]; RESOLUTION_SPECTRA_LEGEND_STYLE...)
        align_ylabels!(axs)
        fit_width!(fig, axs, COL_W)
        spectrum_tail_inset!(fig, top, scan, scan_colors, :Mk; ylimits=(0.0015, 0.045),
            yticks=([0.01, 0.03], [L"10^{-2}", L"3\times10^{-2}"]),
            yminorticks=[0.002, 0.003, 0.005, 0.02, 0.04])
        emit(fig, "magnetic_spectra_combined"; fig_dir, preview_dir)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) <= 1
        println(make_combined_magnetic_spectra(ARGS...))
    elseif length(ARGS) == 3 && ARGS[2] == "--estimator-hash"
        println(make_combined_magnetic_spectra(ARGS[1]; estimator_hash=ARGS[3]))
    else
        error("Usage: combined_magnetic_spectra.jl [CACHE_DIRECTORY [--estimator-hash SHA256]]")
    end
end
