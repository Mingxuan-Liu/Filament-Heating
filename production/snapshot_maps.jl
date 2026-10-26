# Six latest-state midplane maps with shared heating scales.
# Read only cached slices; report sampling and display-floor statistics.

include(joinpath(@__DIR__, "cache_io.jl"))

"""Cached slice fields and shared style keys, in row-major panel order."""
const FIG01_MAPS = [
    (field = :rho,       cmap = CMAP.rho,   crange = CRANGE.rho,   label = LBL.rho),
    (field = :T,         cmap = CMAP.T,     crange = CRANGE.T,     label = LBL.T),
    (field = :beta,      cmap = CMAP.beta,  crange = CRANGE.beta,  label = LBL.beta),
    (field = :ohm,       cmap = CMAP.heat,  crange = CRANGE.heat,  label = LBL.ohm_cgs),
    (field = :visc,      cmap = CMAP.heat,  crange = CRANGE.heat,  label = LBL.visc_cgs),
    (field = :ratio_tot, cmap = CMAP.ratio, crange = CRANGE.ratio, label = LBL.ratioT),
]

const FIG01_NROW, FIG01_NCOL = 2, 3

"""Extend cell-center coordinates by half a cell to recover the heatmap’s physical edges."""
function _edge_span(v)
    lo, hi = Float64(first(v)), Float64(last(v))
    h = (hi - lo) / (2 * (length(v) - 1))
    return (lo - h, hi + h)
end

"""Apply the color-range floor for logarithmic display and report affected cells.
Physical zeros remain represented by the lowest color rather than a missing-data mask."""
function _log_floor(field, crange, what::AbstractString)
    lo, hi = first(crange), last(crange)
    n   = count(<(lo), field)
    nz  = count(iszero, field)
    nhi = count(>(hi), field)          # not clamped — reported so the picture is two-sided
    tot = length(field)
    pct(k) = round(100 * k / tot; digits = 1)
    n   > 0 && @info "the snapshot maps: $n / $tot ($(pct(n)) %) $what cells below the colorbar " *
                     "floor $lo ($nz of them exactly zero) — clamped to it, i.e. drawn " *
                     "saturated at the low end rather than dropped."
    nhi > 0 && @info "the snapshot maps: $nhi / $tot ($(pct(nhi)) %) $what cells above the colorbar " *
                     "ceiling $hi — drawn saturated at the high end (not clamped; log10 " *
                     "handles them). Both tails are reported so the panel's saturation " *
                     "is never one-sided guesswork."
    return max.(Float64.(field), lo)
end

"""Render the latest cached midplane as six square panels at double-column width."""
function make_snapshot_maps(run_name::AbstractString = SNAPSHOT_MAPS_RUN)
    has_snapshot_cache(run_name) || error(
        "No snapshot cache for $run_name. Reduce its latest midplane first: " *
        "julia --project=. -t auto production/make_all.jl --run $run_name --figs snapshot_maps --stage reduce")
    s = last_snapshot_cache(run_name)
    s.slices === nothing &&
        error("make_snapshot_maps: $(basename(s.path)) holds no slices — reduce it with kinds including :slices.")

    xs, ys = s.slices.x, s.slices.y
    xlim, ylim = _edge_span(xs), _edge_span(ys)

    with_theme(APJ_THEME) do
        # Estimate panel dimensions, then fit using measured label and colorbar space.
        w_ydec = 3.5 * FS_LABEL
        h_band = 4.0 * FS_LABEL                       # bar + tick labels + label, per colorbar row
        p      = (TEXT_W - w_ydec - (FIG01_NCOL - 1) * COL_GAP) / FIG01_NCOL
        height = FIG01_NROW * p + 2 * h_band + 3 * ROW_GAP

        fig = apj_figure(:double; height = height)
        gl  = fig[1, 1] = GridLayout()

        axs = Matrix{Axis}(undef, FIG01_NROW, FIG01_NCOL)
        heatmaps = Matrix{Any}(undef, FIG01_NROW, FIG01_NCOL)
        for (i, m) in enumerate(FIG01_MAPS)
            r, c = fldmod1(i, FIG01_NCOL)             # row-major over FIG01_MAPS

            ax = Axis(gl[r + 1, c]; width = p, height = p, aspect = DataAspect(),
                      ylabel = c == 1 ? LBL.xy : "",
                      xticks = lin_ticks(MAP_XY_TICKS),
                      yticks = lin_ticks(MAP_XY_TICKS))
            axs[r, c] = ax

            field = _log_floor(getproperty(s.slices, m.field), m.crange, String(m.field))
            hm = heatmap!(ax, xs, ys, field;
                          colormap = m.cmap, colorrange = m.crange, colorscale = log10,
                          rasterize = RASTER_SCALE)
            heatmaps[r, c] = hm

            # Set spatial limits to the full cell-edge extent.
            xlims!(ax, xlim...); ylims!(ax, ylim...)
            hidemap!(ax; left = c == 1, bottom = false)

            # Top colorbars sit above their maps; lower colorbars sit below.
            # Suppress end labels that would collide with neighboring bars.
            Colorbar(gl[r == 1 ? 1 : FIG01_NROW + 2, c], hm;
                     vertical = false, flipaxis = r == 1, label = m.label,
                     ticks = decade_ticks(m.crange), minorticks = logx().xminorticks)
        end

        colgap!(gl, COL_GAP); rowgap!(gl, ROW_GAP)
        fit_width!(fig, vec(axs), TEXT_W)
        for (ax, hm) in zip(axs, heatmaps)
            hm.rasterize[] = max(RASTER_SCALE,
                ceil(Int, max(length(xs) / ax.width[], length(ys) / ax.height[])))
        end

        # Report native slice sampling separately from rasterized display resolution.
        @info "the snapshot maps: $run_name, snapshot $(s.index), t/t_eddy=$(s.t_eddy); " *
              "$(length(xs))×$(length(ys)) slice in a " *
              "$(round(axs[1, 1].width[] / PT_PER_IN; digits = 2)) in panel ⇒ " *
              "$(round(Int, length(xs) / (axs[1, 1].width[] / PT_PER_IN))) dpi " *
              "(PDF raster scale $(heatmaps[1, 1].rasterize[]) px/pt; ≥ 300 dpi required at print size)."
        emit(fig, "snapshot_maps")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    cfg = parse_cli(); banner(cfg)
    make_snapshot_maps(snapshot_maps_run(cfg))
end
