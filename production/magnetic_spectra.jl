# Compensated magnetic energy per unit wavenumber from native FFT shell caches.
include(joinpath(@__DIR__, "cache_io.jl"))
include(joinpath(@__DIR__, "spectrum_density.jl"))

"""Format a resolution and transport coefficient without nested LaTeX delimiters."""
function spectra_label(nx1::Integer, eta::Real; with_res::Bool = true)
    eta_body = strip(string(eta_label(eta)), '$')
    with_res || return L"%$(eta_body)"
    res = strip(string(res_label(nx1)), '$')
    return L"%$(res),\; %$(eta_body)"
end

"""`(run, nx1, eta, t_eddy, kn, Mk)` per run, sorted by resolution and then by decreasing η."""
function spectra_series(names; production::Bool = false)
    series = NamedTuple[]
    for name in names
        fix = "julia --project=. -t auto production/reduce.jl --run $name"
        rc, s = try
            (run_cache(name), last_snapshot_cache(name))
        catch err
            production && rethrow()      # the cache reader's own message names the fix
            @warn "the magnetic-spectra figure: SKIPPING \"$name\" — no usable cache: " *
                  first(split(sprint(showerror, err), '\n')) * "\n    Reduce it: $fix"
            continue
        end
        if s.spectra === nothing
            production && error("PRODUCTION mode: cache for \"$name\" holds no spectra. $fix")
            @warn "the magnetic-spectra figure: SKIPPING \"$name\" — cached snapshot has no spectra group. " *
                  "Reduce it:\n    $fix"
            continue
        end
        density = compensated_shell_densities(s.spectra, rc.attr["Lx1"])
        kn, Mk = smooth_spectrum(density.kn, density.Mk)
        push!(series, (run    = String(name),
                       nx1    = Int(get(rc.attr, "nx1", 0)),
                       eta    = Float64(get(rc.attr, "eta_ohm", NaN)),
                       t_eddy = s.t_eddy,
                       kn     = kn,
                       Mk     = Mk))
    end
    sort!(series; by = s -> (s.nx1, -s.eta))
    return series
end

"""Draw previously reduced spectra, returning handles in their original drawing order."""
function spectrum_lines!(ax, series, colors, channel; label_snapshot=false)
    show_resolution = label_snapshot || !allequal(s.nx1 for s in series)
    return map(series, colors) do s, color
        k, energy = finite_pairs(s.kn, getproperty(s, channel))
        label = spectra_label(s.nx1, s.eta; with_res=show_resolution)
        if label_snapshot
            body = strip(string(label), '$')
            label = L"%$(body),\; t/t_{\mathrm{eddy}}=%$(round(s.t_eddy; digits=2))"
        end
        lines!(ax, k, energy; color, linestyle=LS_DATA, label)
    end
end

magnetic_spectrum_lines!(ax, series, colors; label_snapshot=false) =
    spectrum_lines!(ax, series, colors, :Mk; label_snapshot)

"""Apply the coefficient colors, legend order, and resolution label of the appendix scan."""
function spectrum_scan_panel!(ax, scan, colors, channel)
    curves = reverse(spectrum_lines!(ax, scan, colors, channel))
    axislegend(ax, curves, [c.label[] for c in curves]; position=(0.23, 0.015))
    annot!(ax, (0.035, 0.965), res_label(first(scan).nx1))
end

"""Magnify the same final 512³ shell in each appendix spectrum panel."""
function spectrum_tail_inset!(fig, ax, scan, colors, channel; ylimits, yticks, yminorticks)
    klo, khi = 298.0, 348.0
    ylo, yhi = ylimits
    lines!(ax, [klo, khi, khi, klo, klo], [ylo, ylo, yhi, yhi, ylo];
           SPECTRA_TAIL_BOUNDARY_STYLE...)

    box = ax.scene.viewport[]
    x, y = box.origin
    w, h = box.widths
    inset = Axis(fig; bbox=BBox(x + 0.831w, x + 0.978w, y + 0.27h, y + 0.947h),
                 xscale=log10, yscale=log10, xticks=([300, 330], ["300", "330"]),
                 yticks,
                 xticklabelsize=FS_MIN, yticklabelsize=FS_MIN,
                 xticklabelpad=2, yticklabelpad=2, xticksize=2.5, yticksize=2.5,
                 spinewidth=0.8, xtickwidth=0.8, ytickwidth=0.8,
                 xticksmirrored=false, yticksmirrored=false,
                 xminorticks=[310, 320, 340], yminorticks,
                 xminorticksize=1.5, yminorticksize=1.5)
    for (s, color) in zip(scan, colors)
        energy = getproperty(s, channel)
        lines!(inset, s.kn, energy; color, linestyle=LS_DATA, linewidth=LW_REF)
        scatter!(inset, [last(s.kn)], [last(energy)]; color, SPECTRA_TAIL_MARKER_STYLE...)
    end
    limits!(inset, klo, khi, ylo, yhi)
    return inset
end
