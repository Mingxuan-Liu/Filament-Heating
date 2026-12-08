# Render the appendix emissivity slice from linear native-cell data.
# julia --project=. production/appendix_emission_maps.jl MAP_DATA.h5 OUTPUT_DIR [--slice-only] [--config-hash SHA256]
include(joinpath(@__DIR__, "apj_style.jl"))
using HDF5, Statistics, TOML, SHA

function read_appendix_emission_maps(path; slice_only=false, config_hash=nothing)
    cfgpath = joinpath(REPO_ROOT, "emission_config.toml")
    cfg = TOML.parsefile(cfgpath)
    expected_hash = isnothing(config_hash) ? bytes2hex(open(sha256, cfgpath)) : String(config_hash)
    occursin(r"^[0-9a-f]{64}$", expected_hash) || error("Expected a lowercase SHA256 configuration digest")
    h5open(path) do f
        attr = Dict(k => read_attribute(f, k) for k in keys(attrs(f)))
        full = attr["schema_version"] == 1
        if full
            attr["redshift"] == 0 && attr["projection_units"] == "erg s^-1 cm^-2 arcsec^-2" ||
                error("Unexpected projection units or redshift")
        else
            attr["schema_version"] == 2 && get(attr, "product", "") == "slice" ||
                error("Unknown emission map cache schema or product")
            slice_only || error("This cache contains only the native emissivity plane. Render with --slice-only.")
        end
        attr["los"] == "x3" && attr["array_axes_julia"] == "x1,x2" &&
            attr["array_axes_h5py"] == "x2,x1" &&
            attr["prescription"] == "schure_fi" && attr["band_lo_keV"] == 0.5 &&
            attr["band_hi_keV"] == 2 && attr["slice_units"] == "erg s^-1 cm^-3" ||
            error("Unexpected map geometry, prescription, band, or units")
        attr["config_hash"] == expected_hash ||
            error("Map cache and selected emission configuration differ")
        for (key, table) in (("halpha",cfg["halpha"]["table_fiducial"]),("xray",cfg["xray"]["table"]))
            attr[key*"_table_sha256"] == bytes2hex(open(sha256,joinpath(REPO_ROOT,table))) ||
                error("Map cache and configured $key table differ")
        end
        x, y = read(f, "x_kpc"), read(f, "y_kpc")
        nx, spacing = attr["nx"], attr["spacing_kpc"]
        length(nx) == length(spacing) == 3 && all(n -> n isa Integer && n >= 2,nx) &&
            all(s -> isfinite(s) && s > 0,spacing) && attr["slice_index_julia"] == cld(nx[3],2) &&
            isfinite(attr["slice_coordinate_kpc"]) || error("Invalid native grid or midplane in $path")
        for (d,coord) in enumerate((x,y))
            coord isa AbstractVector && length(coord) == nx[d] && all(isfinite,coord) &&
                all(step -> isapprox(step,spacing[d];rtol=1e-8), diff(coord)) ||
                error("x$d coordinates disagree with native grid or spacing in $path")
        end
        function readpair(key)
            fields = (; halpha=read(f, "$key/halpha"), xray=read(f, "$key/xray"))
            for field in fields
                size(field) == (length(x), length(y)) && all(v -> isfinite(v) && v >= 0, field) ||
                    error("Invalid $key shape or intensity in $path")
            end
            return fields
        end
        slice = readpair("slice")
        sb = full ? readpair("projection") : nothing
        return (; x, y, slice, sb, attr)
    end
end

# Screen blending reproduces each calibrated colorbar when the other band is dark.
function slice_rgb(h, x)
    H, X = EMISSION_MAP_STYLE.slice_halpha[h], EMISSION_MAP_STYLE.slice_xray[x]
    return RGBf(1-(1-H.r)*(1-X.r), 1-(1-H.g)*(1-X.g), 1-(1-H.b)*(1-X.b))
end

function slice_stretch(field, (lo, hi))
    decades = log10(hi / lo)
    return @. log10(clamp(field, lo, hi) / lo) / decades
end

function map_extent(x)
    dx = x[2]-x[1]
    return (first(x)-dx/2, last(x)+dx/2)
end

function emission_axis!(pos, d, width; show_y=true)
    xe, ye = map_extent(d.x), map_extent(d.y)
    ax = Axis(pos; width, height=width*(ye[2]-ye[1])/(xe[2]-xe[1]), aspect=DataAspect(),
              xlabel=L"x\;[\mathrm{kpc}]", ylabel=L"y\;[\mathrm{kpc}]",
              xticks=WilkinsonTicks(5), yticks=WilkinsonTicks(5),
              xminorticksvisible=false, yminorticksvisible=false, DENSITY_AXIS_STYLE...)
    xlims!(ax, xe...); ylims!(ax, ye...)
    show_y || hideydecorations!(ax; ticks=false)
    return ax
end

function map_image!(ax, d, values; kw...)
    image!(ax, Makie.EndPoints(map_extent(d.x)...), Makie.EndPoints(map_extent(d.y)...), values;
           interpolate=false, rasterize=RASTER_SCALE, kw...)
end

function slice_figure(d)
    ha, xr = EMISSION_MAP_STYLE.slice_halpha, EMISSION_MAP_STYLE.slice_xray
    limits = EMISSION_MAP_STYLE.slice_limits
    h = slice_stretch(d.slice.halpha, limits)
    x = slice_stretch(d.slice.xray, limits)
    fig = apj_figure(:single; height=COL_W+70, padding=EMISSION_MAP_STYLE.slice_padding)
    g = fig[1,1] = GridLayout()
    ax = emission_axis!(g[2,1], d, COL_W-32)
    ax.ylabel = L"\ell\;[\mathrm{kpc}]"
    # The main-text maps mark quarter-box intervals. Here those marks are in kpc.
    physical_ticks((lo,hi)) = lin_ticks((lo+hi)/2 .+ (hi-lo).*MAP_XY_TICKS)
    ax.xticks = physical_ticks(map_extent(d.x))
    ax.yticks = physical_ticks(map_extent(d.y))
    hidemap!(ax; left=true, bottom=false)
    im = map_image!(ax, d, slice_rgb.(h,x))
    bands = ((1, ha, L"\epsilon_{\mathrm{H}\alpha}\;[\mathrm{erg\,s^{-1}\,cm^{-3}}]"),
             (3, xr, L"\epsilon_{\mathrm{X}}\;(0.5{-}2\,\mathrm{keV})\;[\mathrm{erg\,s^{-1}\,cm^{-3}}]"))
    ticks = decade_ticks(limits; pad=0)
    for (row, cmap, label) in bands
        Colorbar(g[row,1]; vertical=false, flipaxis=row==1, limits, scale=log10,
                 colormap=cmap, label, ticks,
                 minorticks=logx().xminorticks)
    end
    rowgap!(g, ROW_GAP)
    fit_width!(fig, [ax], COL_W)
    im.rasterize[] = max(RASTER_SCALE, ceil(Int, max(length(d.x)/ax.width[], length(d.y)/ax.height[])))
    return fig, limits
end

function projection_limits(d)
    # Pool the two bands to put both colorbars on the same physical scale.
    pooled = vcat(vec(d.sb.halpha), vec(d.sb.xray))
    lo, hi = quantile(pooled, collect(EMISSION_MAP_STYLE.sb_quantiles))
    0 < lo < hi || error("The projected maps require positive logarithmic display limits")
    return (lo, hi)
end

function projection_figure(d; maps=d.sb, heading=nothing, sb_range=projection_limits(d))
    lo, hi = sb_range
    exponent = floor(Int, log10(hi))
    unit = 10.0^exponent
    fig = apj_figure(:double; height=TEXT_W/2+65, padding=6)
    g = fig[1,1] = GridLayout()
    limits = (lo/unit, hi/unit)
    # Keep end labels clear of interior ticks across different snapshots.
    lv = log10.(limits)
    candidates = Makie.get_tickvalues(WilkinsonTicks(6), limits...)
    interior = filter(v -> v > 0 && 0.12 < (log10(v)-lv[1])/(lv[2]-lv[1]) < 0.88, candidates)
    ticks = [limits[1]; interior; limits[2]]
    labelrow = isnothing(heading) ? 1 : 2
    isnothing(heading) || Label(g[1,1:2], heading; fontsize=FS_LABEL)
    bands = (("Hα", maps.halpha, EMISSION_MAP_STYLE.sb_halpha, raw"\mathrm{H}\alpha"),
             ("Soft X-ray (0.5–2 keV)", maps.xray, EMISSION_MAP_STYLE.sb_xray, raw"\mathrm{X}"))
    axes = Axis[]
    for (col, (title, field, cmap, symbol)) in enumerate(bands)
        Label(g[labelrow,col], title; fontsize=FS_LABEL)
        ax = emission_axis!(g[labelrow+1,col], d, (TEXT_W-42)/2; show_y=col==1)
        push!(axes,ax)
        map_image!(ax, d, clamp.(field,lo,hi) ./ unit; colormap=cmap,
                   colorscale=log10, colorrange=limits)
        label = L"\mathrm{SB}_{%$symbol}\;[10^{%$exponent}\;\mathrm{erg\,s^{-1}\,cm^{-2}\,arcsec^{-2}}]"
        Colorbar(g[labelrow+2,col]; vertical=false, flipaxis=false, width=Relative(0.9),
                 limits, scale=log10, colormap=cmap,
                 lowclip=:black, highclip=last(Makie.to_colormap(cmap)),
                 ticks=(ticks, [@sprintf("%.3g", t) for t in ticks]), minorticksvisible=false, label)
    end
    rowgap!(g, ROW_GAP); colgap!(g, 3COL_GAP)
    fit_width!(fig, axes, TEXT_W)
    return fig, (lo, hi)
end

# Store provenance in PDF document information, so detached figures retain
# their source and display settings without putting a checksum on the page.
function write_map_pdf(fig, path, title, subject)
    mktemp(dirname(path)) do tmp, io
        Makie.update_state_before_display!(fig)
        mime = MIME"application/pdf"()
        screen = Makie.getscreen(CairoMakie, fig.scene, Dict{Symbol,Any}(:pt_per_unit=>1), io, mime)
        for (key, value) in [(0, title), (2, subject)]  # Cairo PDF Title, Subject
            ccall((:cairo_pdf_surface_set_metadata, CairoMakie.Cairo.libcairo), Cvoid,
                  (Ptr{Cvoid}, Cint, Cstring), screen.surface.ptr, key, value)
        end
        Makie.backend_show(screen, io, mime, fig.scene, fig)
        close(io)
        mv(tmp, path; force=true)
    end
end

function render_appendix_emission_maps(cache, out; slice_only=false, config_hash=nothing)
    d = read_appendix_emission_maps(cache; slice_only, config_hash)
    mkpath(out)
    meta = Dict{String,Any}("cache_sha256"=>bytes2hex(open(sha256,cache)),
           "run"=>d.attr["run"], "snapshot"=>d.attr["snapshot_file"],
           "config_hash"=>d.attr["config_hash"], "time_eddy"=>d.attr["time_eddy"],
           "slice_coordinate_kpc"=>d.attr["slice_coordinate_kpc"])
    with_theme(APJ_THEME) do
        slice, limits = slice_figure(d)
        common = join([d.attr["snapshot_file"],"time_code=$(d.attr["time_code"])",
            "schure_fi; 0.5-2 keV; coefficients clamped below 10000 K",
            "config_sha256=$(d.attr["config_hash"])", "cache_sha256=$(meta["cache_sha256"])"],"; ")
        write_map_pdf(slice, joinpath(out,"emissivity_midplane.pdf"), "Hα and soft X-ray emissivity",
            "$common; x3=$(d.attr["slice_coordinate_kpc"]) kpc; screen blend; shared log range $limits erg s^-1 cm^-3")
        function display_bounds(field, r)
            return Dict{String,Any}("limits"=>collect(r), "fraction_below"=>count(<(r[1]),field)/length(field),
                                    "fraction_above"=>count(>(r[2]),field)/length(field))
        end
        if !isnothing(d.sb)
            sb_range = projection_limits(d)
            if !slice_only
                sb, _ = projection_figure(d; sb_range)
                write_map_pdf(sb, joinpath(out,"emission_surface_brightness.pdf"), "Intrinsic surface brightness",
                    "$common; full x3 column; cosmological redshift 0; common log display range $sb_range erg s^-1 cm^-2 arcsec^-2")
            end
            meta["sb_halpha"] = display_bounds(d.sb.halpha, sb_range)
            meta["sb_xray"] = display_bounds(d.sb.xray, sb_range)
            meta["sb_pooled_quantiles"] = collect(EMISSION_MAP_STYLE.sb_quantiles)
            meta["sb_display"] = "log10"
            meta["sb_palettes"] = ["Halpha: purple", "0.5-2 keV: blue"]
        end
        meta["slice_halpha"] = display_bounds(d.slice.halpha, limits)
        meta["slice_xray"] = display_bounds(d.slice.xray, limits)
        meta["slice_display"] = "shared fixed log10 emissivity in erg s^-1 cm^-3"
        meta["slice_blend"] = "screen in display RGB, 1 - (1 - Halpha) * (1 - Xray) per component"
        meta["slice_palettes"] = ["Halpha: plum, magenta, coral, peach", "soft X-ray: navy, blue, cyan"]
        open(io -> TOML.print(io,meta; sorted=true), joinpath(out,"display.toml"), "w")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    usage = "Usage: appendix_emission_maps.jl MAP_DATA.h5 OUTPUT_DIR [--slice-only] [--config-hash SHA256]"
    length(ARGS) >= 2 || error(usage)
    let options = Dict{String,Any}(), i = 3
        while i <= length(ARGS)
            option = ARGS[i]
            haskey(options, option) && error("Repeated option $option")
            if option == "--slice-only"
                options[option] = true
            elseif option == "--config-hash" && i < length(ARGS)
                i += 1
                options[option] = ARGS[i]
            else
                error(usage)
            end
            i += 1
        end
        render_appendix_emission_maps(ARGS[1], ARGS[2];
            slice_only=get(options, "--slice-only", false), config_hash=get(options, "--config-hash", nothing))
    end
end
