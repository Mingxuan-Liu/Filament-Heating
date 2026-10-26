# Time-evolution panels from selected Athena++ snapshots.
# Shared plotting helpers are also used by the production figures.

using CairoMakie
using OhMyThreads: tmap

include("field_deriver.jl")
include("parameters.jl")
include("file_reader.jl")        # `interp_cool_table` — Λ(T) for the cooling columns
include("magnetic_lic.jl")       # deterministic 2-D magnetic-field texture

# Helper Functions

"""
    log_tickvalues(clims; max_ticks=3)

Generate integer tick values for log-scale colorbar within given limits,
capping at `max_ticks` evenly spaced values to avoid label crowding.
"""
function log_tickvalues(clims; max_ticks=3)
    vmin, vmax = clims
    all_ticks = collect(ceil(Int, vmin):floor(Int, vmax))
    length(all_ticks) <= max_ticks && return all_ticks
    idxs = round.(Int, range(1, length(all_ticks), length=max_ticks))
    return all_ticks[idxs]
end

"""
    log_ticklabels(ticks)

Convert log10 tick values to readable labels (0.01, 0.1, 1, 10, 100, etc.)
"""
function log_ticklabels(ticks)
    labels = String[]
    for t in ticks
        if t == 0
            push!(labels, "1")
        elseif t == -1
            push!(labels, "0.1")
        elseif t == -2
            push!(labels, "0.01")
        elseif t == -3
            push!(labels, "0.001")
        elseif t == -4
            push!(labels, "0.0001")
        elseif t == 1
            push!(labels, "10")
        elseif t == 2
            push!(labels, "100")
        elseif t == 3
            push!(labels, "1000")
        else
            push!(labels, "10" * Makie.UnicodeFun.to_superscript(t))
        end
    end
    return labels
end

"""
    add_panel!(fig, row_img, col, x1, x2, field_slice, colormap, clims; 
               show_colorbar=false, label_str="", spacer_frac=0.05, cbar_frac=0.55,
               ticklabelsize=18, labelfontsize=24)

Add a heatmap panel to the figure, optionally with a colorbar above.

# Arguments
- `fig`: The Figure object
- `row_img`: Row index for the heatmap
- `col`: Column index for the heatmap
- `x1`, `x2`: Coordinate arrays
- `field_slice`: 2D array (already in log10 scale)
- `colormap`: Colormap symbol
- `clims`: (min, max) color limits in log10 space
- `show_colorbar`: Whether to add a colorbar above this panel (default: false)
- `label_str`: LaTeX string for colorbar label (only used if show_colorbar=true)
- `spacer_frac`: Fraction of the width of the colorbar row to leave empty (default: 0.05)
- `cbar_frac`: Fraction of the colorbar row to use for the colorbar (default: 0.55)
- `ticklabelsize`: Font size for the colorbar tick labels (default: 18)
- `labelfontsize`: Font size for the colorbar label (default: 24)
- `nan_color`: Colour for NaN cells (default: `:transparent`); masked-field
  panels (e.g. skin_analysis.jl) pass a neutral gray so the domain stays visible

# Returns
- `ax`: The Axis object
- `hm`: The Heatmap object
"""
function add_panel!(fig, row_img, col, x1, x2, field_slice, colormap, clims;
                    show_colorbar::Bool=false, label_str="",
                    spacer_frac=0.05, cbar_frac=0.55,
                    ticklabelsize=18, labelfontsize=24,
                    nan_color=:transparent)
    ax = Axis(fig[row_img, col],
              aspect = DataAspect(),
              xticksvisible = false, yticksvisible = false,
              xticklabelsvisible = false, yticklabelsvisible = false,
              xlabelvisible = false, ylabelvisible = false,
              leftspinevisible = false, rightspinevisible = false,
              topspinevisible = false, bottomspinevisible = false
    )

    hm = heatmap!(ax, x1, x2, field_slice,
                  colormap = colormap, colorrange = clims, rasterize = 4,
                  nan_color = nan_color
    )

    if show_colorbar
        gl = fig[row_img - 1, col] = GridLayout()
        ticks = log_tickvalues(clims)
        labels = log_ticklabels(ticks)

        Colorbar(gl[1, 1], hm,
                 vertical = false, height = 12,
                 ticks = (ticks, labels), ticksvisible = true, ticksize = 6,
                 tickalign = 1, ticklabelsize = ticklabelsize, flipaxis = true,
        )
        Label(gl[1, 2], label_str,
              fontsize = labelfontsize, halign = :left, valign = :center)

        colsize!(gl, 1, Relative(cbar_frac))
        colsize!(gl, 2, Auto())
        colgap!(gl, 10)
        gl.alignmode = Outside(spacer_frac * 100)
    end

    return ax, hm
end

# Main Plotting Function

"""
    plot_evolution(params::SimulationParameters,
                   snapshots_data::Vector{<:NamedTuple},
                   cool_table::Dict)

Produce a multi-row evolution figure from pre-loaded snapshot data.

# Arguments
- `params`: A `SimulationParameters` struct (provides normalization constants
  `rho0`, `B0`, `pgas0`, grid spacings `dx1`/`dx2`/`dx3`, etc.).
- `snapshots_data`: A `Vector` of `NamedTuple`s, each with fields:
    - `t_eddy::Float64` — snapshot time normalized by the eddy turnover time
    - `data::Dict{String,Any}` — the dictionary returned by `read_hdf5`,
      containing `"x1"`, `"x2"`, `"x3"`, `"rho"`, `"press"`, `"Bcc1"`, `"Bcc2"`, `"Bcc3"`.
- `cool_table`: Dict returned by `read_cool_table` (`"T"` in K and `"Lambda"`
  in erg cm³ s⁻¹), used to colour the rightmost two columns:
    - **Column 5** — the Ohmic-heating-to-cooling ratio
      ``\\eta J^2 / (n_e n_H \\Lambda)`` (dimensionless; same cell-level quantity
      as `avg_heat_cool_frac` in `diagnosis.jl`). It is *not* normalised; the
      colorbar spans 0.1–10. A purple-on-dark colormap is used so the
      reconnection-heated, near-balance (ratio → 1) filaments glow purple,
      mimicking false-colour Hα filament images.
    - **Column 6** — the cooling time
      ``t_c \\equiv (3/2)\\,n k_{\\rm B} T / (n_e n_H \\Lambda)``, plotted
      **dimensionlessly** as ``t_c/t_{c,0}`` (normalised by its value at the
      input initial state ``\\rho = \\rho_0``, ``T = T_0``).

# Keywords
- `beta_lic=true`: overlay LIC of `(Bcc1, Bcc2)` on the same x1–x2 midplane as β.
  This indicates projected orientation, not arrow polarity, strength, or 3-D alignment.
- `lic_alpha=0.65`: maximum opacity of the light/dark texture; β keeps its colorbar.
- `lic_max_pixels=512`, `lic_half_length=16`: display-resolution cap and streamline
  half-length in texture pixels. The scalar maps keep their original resolution.
  Both full-cube and `read_hdf5_midplane` dictionaries are accepted.

# Returns
- `fig`: The Makie `Figure` object.
"""
function plot_evolution(params::SimulationParameters,
                        snapshots_data::Vector{<:NamedTuple},
                        cool_table::Dict;
                        beta_lic::Bool = true, lic_alpha::Real = 0.65,
                        lic_max_pixels::Int = 512, lic_half_length::Real = 16)
    n_rows = length(snapshots_data)
    n_rows == 0 && error("snapshots_data is empty; nothing to plot.")
    0 <= lic_alpha <= 1 || throw(ArgumentError("lic_alpha must lie in [0, 1]"))
    # Use the run's own boundary conditions; never wrap a non-periodic edge.
    periodic = ntuple(2) do d
        get(params.raw, "ix$(d)_bc", "") == "periodic" &&
        get(params.raw, "ox$(d)_bc", "") == "periodic"
    end

    # Normalization constants from params
    dx1, dx2, dx3 = params.dx1, params.dx2, params.dx3
    rho0 = params.rho0
    B0   = params.B0
    T0   = params.T0
    units = params.units

    # Initial-state reference for the cooling-time column (column 6)
    # t_cool is normalised by its value at the *input* initial state (ρ = rho0,
    # T = T0). The IC has small density / temperature perturbations, but the
    # input values are the right reference for diagnostic comparison.
    # (Column 5, the η J²/(nₑn_HΛ) ratio, is dimensionless and needs no reference.)
    T0_cgs   = params.temp0_cgs
    n0_cgs   = rho0 * units.n_cgs                                          # [cm⁻³]
    Lambda0  = interp_cool_table(cool_table, T0_cgs; column = "Lambda")    # [erg cm³ s⁻¹]
    tcool0   = cooling_time_cgs(n0_cgs, T0_cgs, Lambda0; gamma = params.gamma)  # t_cool,0 [s] (n_e n_H Λ)

    # cgs conversion factor for η J²: code (η J²) × (pres_cgs / time_cgs) →
    # erg cm⁻³ s⁻¹, matching `avg_ohm` / `avg_heat_cool_frac` (μ₀ = 1 units).
    ηJ2_to_cgs = units.pres_cgs / units.time_cgs

    # Colormaps & color limits & labels
    cmap_rho   = Reverse(:lisbon)
    cmap_J     = :thermal
    cmap_beta  = Reverse(:managua)
    cmap_T     = Reverse(:roma)

    # Use a dark-to-purple ramp for the heating/cooling ratio.
    cmap_HC     = :lipari

    # Column 6 — t_cool/t_cool,0: Reverse(:RdBu) → LOW=blue, HIGH=red, so
    # short cooling time (fast cooling) reads blue and long reads red.
    cmap_tcool = Reverse(:RdBu)

    # Colour limits are fixed (not per-snapshot autoscaled) so panels are comparable across
    # rows, snapshots and runs. Written as log10 of the *linear* range each colorbar shows,
    # since the panels plot log10 of the field; edit the linear numbers, not the exponents.
    rho_clims   = (log10(0.01),  log10(10.0))
    J_clims     = (log10(0.1),   log10(10.0))
    beta_clims  = (log10(0.1),   log10(100.0))
    T_clims     = (log10(0.005), log10(80.0))
    HC_clims    = (log10(0.1),   log10(10.0))
    tcool_clims = (log10(0.1),   log10(10.0))

    panel_config = [
        (cmap_rho,   rho_clims,   L"\rho/\rho_0"),
        (cmap_J,     J_clims,     L"|\vec{j}|/j_0"),
        (cmap_beta,  beta_clims,  L"\beta"),
        (cmap_T,     T_clims,     L"T/T_0"),
        (cmap_HC,    HC_clims,    L"\eta J^2 / (n_e n_H \Lambda)"),
        (cmap_tcool, tcool_clims, L"\tau_c/\tau_{c,0}"),
    ]
    n_cols = length(panel_config)

    # Figure layout
    # Scale figure width so each column gets the same on-screen footprint
    # regardless of n_cols (≈ 190 px / column, matching the original 4-col layout).
    col_width_target = 190
    fig_width  = 44 + n_cols * col_width_target
    col_width  = (fig_width - 44) / n_cols
    fig_height = round(Int, 50 + col_width * n_rows)
    # Figure padding: left, right, bottom, top
    fig = Figure(size = (fig_width, fig_height), figure_padding = (5, 15, 35, 5))

    all_axes = []

    # Phase 1 (parallel): per-snapshot mid-plane slices (pure numeric)
    # The per-cell cooling-table interpolation (kernel unchanged) dominates the
    # per-snapshot cost; it and the derived-field math are independent across
    # snapshots and touch no Makie state. Concurrency is memory-capped (each task
    # works only on the displayed plane). Rendering is deferred to Phase 2.
    npixels = params.nx1 * params.nx2
    nt = safe_ntasks(npixels * 128; reserved = resident_bytes(snapshots_data),
                     cap = min(n_rows, Threads.nthreads()))
    println("  Evolution: $n_rows snapshot(s), $nt concurrent on $(Threads.nthreads()) thread(s) …")

    computed = tmap(eachindex(snapshots_data); ntasks = nt) do row_idx
        data = snapshots_data[row_idx].data

        x1, x2, x3 = data["x1"], data["x2"], data["x3"]
        nz    = length(x3)
        k_mid = get(data, "k_mid", max(1, nz ÷ 2))  # full cube OR slice-only reader

        # Every displayed quantity is cell-local: derive ONLY the displayed plane.
        # At 1024³ this avoids tens of GiB of unused cubes and 10⁹ interpolations.
        rho   = @view data["rho"][:, :, k_mid]
        press = @view data["press"][:, :, k_mid]
        temp  = temperature(rho, press)
        bx, by, bz = (view(data[key], :, :, k_mid) for key in ("Bcc1", "Bcc2", "Bcc3"))
        J_mag = @view data["current_density"][:, :, k_mid]   # in-situ |J| = |∇×B| (code units, from the pgen)
        beta  = plasma_beta(press, bx, by, bz)

        # Cell-level cooling diagnostics
        # nₑn_HΛ and t_cool follow the same recipe as `avg_Edot_cool` / `avg_tcool`;
        # the heating/cooling ratio follows `avg_heat_cool_frac`.
        n_cgs   = rho .* units.n_cgs                   # [cm⁻³]
        T_cgs   = temp .* units.temp_cgs               # [K]
        # Hoist the cooling-table columns ONCE as concrete vectors so the per-cell
        # interpolation (once per displayed cell) is type-stable and allocation-
        # free. Going through the Dict + keyword wrapper each iteration was the
        # 1024³ allocation storm / multi-hour bottleneck (see interp_cool_table).
        T_tab   = cool_table["T"]::Vector{Float64}
        Lam_tab = cool_table["Lambda"]::Vector{Float64}
        Lambda_slice = Array{Float64}(undef, size(T_cgs))
        @inbounds for i in eachindex(T_cgs)
            Lambda_slice[i] = interp_cool_table(T_tab, Lam_tab, Float64(T_cgs[i]))
        end
        cool_cgs = cooling_rate_cgs.(n_cgs, Lambda_slice)                   # n_e n_H Λ [erg cm⁻³ s⁻¹]
        ηJ2_cgs  = view(data["ohmic_heating"], :, :, k_mid) .* ηJ2_to_cgs                   # in-situ η J² [erg cm⁻³ s⁻¹]

        hc_ratio    = ηJ2_cgs ./ cool_cgs                                # η J² / (n_e n_H Λ)  [dimensionless]
        tcool_ratio = cooling_time_cgs.(n_cgs, T_cgs, Lambda_slice; gamma = params.gamma) ./ tcool0  # t_cool / t_cool,0

        # Log-normalized mid-plane slices. All six columns are dimensionless and
        # O(1), so the standard `eps(Float32)` log floor is appropriate
        # everywhere (no cgs-scale clamping problem). For the ratio column the
        # floor only guards cells with J = 0 (η J² = 0 → log of zero).
        slices = [
            log10.(max.(rho ./ rho0,          eps(Float32))),
            log10.(max.(J_mag ./ (B0 / dx1),  eps(Float32))),
            log10.(max.(beta,                 eps(Float32))),
            log10.(max.(temp ./ T0,           eps(Float32))),
            log10.(max.(hc_ratio,             eps(Float32))),
            log10.(max.(tcool_ratio,          eps(Float32))),
        ]
        lic = beta_lic ? magnetic_lic(x1, x2, bx, by;
                                     periodic = periodic, max_pixels = lic_max_pixels,
                                     half_length = lic_half_length) : nothing
        (x1 = x1, x2 = x2, slices = slices, lic = lic,
         t_eddy = snapshots_data[row_idx].t_eddy)
    end

    # Phase 2 (serial): render heatmap grid (CairoMakie not thread-safe)
    for (row_idx, r) in enumerate(computed)
        # Row 1 = colorbar row; image rows start at 2
        img_row = row_idx + 1

        # Time label (left column)
        t_norm = round(r.t_eddy, digits=2)
        time_str = L"$t/t_{\mathrm{eddy}} = %$t_norm$"
        Label(fig[img_row, 1], time_str, rotation = π/2, fontsize = 20, halign = :center, valign = :center)

        # Plot each column
        for (col_idx, (cmap, clims, label)) in enumerate(panel_config)
            fig_col = col_idx + 1
            show_cb = (row_idx == 1)

            ax, _ = add_panel!(fig, img_row, fig_col,
                               r.x1, r.x2, r.slices[col_idx], cmap, clims;
                               show_colorbar=show_cb, label_str=label,
                               spacer_frac=0.05, cbar_frac=0.60,
                               ticklabelsize=12, labelfontsize=20)
            if col_idx == 3 && r.lic !== nothing
                # Signed light/dark texture preserves the underlying β hue. The
                # original heatmap still owns the β colorbar, with identical limits.
                heatmap!(ax, r.lic.x1, r.lic.x2, r.lic.texture;
                         colormap = [RGBAf(0, 0, 0, lic_alpha), RGBAf(0, 0, 0, 0),
                                     RGBAf(1, 1, 1, lic_alpha)],
                         colorrange = (0, 1), nan_color = :transparent,
                         interpolate = true, rasterize = 4)
            end
            push!(all_axes, ax)
        end
    end

    # Layout adjustments
    colsize!(fig.layout, 1, Fixed(44))
    for c in 2:(n_cols + 1)
        colsize!(fig.layout, c, Auto(1))
    end
    rowsize!(fig.layout, 1, Fixed(42))
    for r in 2:(n_rows + 1)
        rowsize!(fig.layout, r, Aspect(2, 1.0))
    end
    colgap!(fig.layout, 0)  # Remove horizontal spacing between columns
    rowgap!(fig.layout, 3)  # Add vertical spacing between rows

    if length(all_axes) > 1
        linkxaxes!(all_axes...)
        linkyaxes!(all_axes...)
    end

    return fig
end

"""
    plot_current_fieldlines(params, snapshots_data; gridsize=(40,40), linewidth=0.9)

Single-panel current-density map of the latest supplied snapshot, with white,
solid streamlines of (B₁, B₂) in the same x₁–x₂ midplane as `plot_evolution`.
Uses saved in-situ |J| and the evolution page's |J|/(B₀/Δx₁) normalization and
color limits. The streamlines describe the slice's projected field, not 3-D
field-line trajectories. Only 2-D arrays are copied; full-cube and midplane-only
reader inputs are both supported.
"""
function plot_current_fieldlines(params::SimulationParameters,
                                 snapshots_data::Vector{<:NamedTuple};
                                 gridsize::Tuple{Int,Int} = (40, 40),
                                 linewidth::Real = 0.9)
    isempty(snapshots_data) && error("snapshots_data is empty; nothing to plot.")
    snap = snapshots_data[argmax(s -> snapshots_data[s].t_eddy, eachindex(snapshots_data))]
    data = snap.data
    x1, x2 = data["x1"], data["x2"]
    k = get(data, "k_mid", max(1, length(data["x3"]) ÷ 2))
    dx, dy = _lic_spacing(x1), _lic_spacing(x2)
    # Copy the plane so the plot's interpolation closure does not retain 3-D B cubes.
    bx, by = data["Bcc1"][:, :, k], data["Bcc2"][:, :, k]
    J = log10.(max.(view(data["current_density"], :, :, k) ./ (params.B0 / params.dx1), eps(Float32)))
    periodic = ntuple(2) do d
        get(params.raw, "ix$(d)_bc", "") == "periodic" &&
        get(params.raw, "ox$(d)_bc", "") == "periodic"
    end
    function field(x, y)
        i, j = 1 + (x-first(x1))/dx, 1 + (y-first(x2))/dy
        u, v = _lic_sample(bx, i, j, periodic), _lic_sample(by, i, j, periodic)
        # Makie terminates at null/non-finite vectors; never invent a direction.
        return isfinite(u) && isfinite(v) ? Point2f(u, v) : Point2f(0, 0)
    end

    fig = Figure(size = (980, 1040), figure_padding = (18, 28, 16, 16),
                 fonts = (; regular = FONT_SERIF))
    ax = Axis(fig[2, 1]; aspect = DataAspect(), xlabel = L"x_1", ylabel = L"x_2",
              title = L"t/t_{\mathrm{eddy}} = %$(round(snap.t_eddy; digits=2))",
              titlesize = 22, xlabelsize = 22, ylabelsize = 22,
              xticklabelsize = 18, yticklabelsize = 18,
              xgridvisible = false, ygridvisible = false)
    limits = (-1.0, 1.0)
    hm = heatmap!(ax, x1, x2, J; colormap = :thermal, colorrange = limits, rasterize = 3)
    # Interpolate the actual B components, then let streamplot normalize the
    # tangent. A quarter-cell physical step resolves direction changes at sheets.
    # Stop traces at the image edge; do not draw a line across a periodic seam.
    streamplot!(ax, field, (first(x1), last(x1)), (first(x2), last(x2));
                color = _ -> :white, linewidth = linewidth, linestyle = :solid,
                arrow_size = 0, gridsize = gridsize, density = 1.0,
                stepsize = 0.25 * min(dx, dy),
                maxsteps = 8 * max(length(x1), length(x2)))
    ticks = log_tickvalues(limits)
    Colorbar(fig[1, 1], hm; vertical = false, label = L"|\vec{j}|/j_0",
             ticks = (ticks, log_ticklabels(ticks)), labelsize = 24,
             ticklabelsize = 18, height = 16)
    xlims!(ax, first(x1)-dx/2, last(x1)+dx/2)
    ylims!(ax, first(x2)-dy/2, last(x2)+dy/2)
    rowgap!(fig.layout, 12)
    return fig
end
