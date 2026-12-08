# Shared publication style, figure geometry, labels, and output paths.

# Imports precede the include guard so macros are available during lowering.
using CairoMakie
using Printf

if !@isdefined(_APJ_STYLE_LOADED)
const _APJ_STYLE_LOADED = true

# One Makie unit is one PDF point when saved with pt_per_unit=1.
CairoMakie.activate!(type = "pdf")

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

include(joinpath(REPO_ROOT, "evolution.jl"))
include(joinpath(REPO_ROOT, "smoothie.jl"))     # spline smoothing used by the spectra figure

# Require bundled fonts to prevent silent font substitution.
for f in (FONT_SERIF, FONT_SERIF_BOLD, FONT_SERIF_ITALIC, FONT_SERIF_BOLDITALIC)
    isfile(f) || error("Bundled font missing: $f — Makie would silently fall back to a sans font.")
end

# AASTeX two-column page geometry, in points.
const PT_PER_IN = 72.0
const COL_W  = 3.36 * PT_PER_IN  # \columnwidth ≈ 242 pt
const TEXT_W = 7.10 * PT_PER_IN  # \textwidth ≈ 511 pt
const MAX_H  = 7.80 * PT_PER_IN  # Reserve caption space within the text height.

const FIG_DIR     = get(ENV, "APJ_FIG_DIR",   normpath(joinpath(REPO_ROOT, "..", "Paper", "figures")))
const CACHE_DIR   = get(ENV, "APJ_CACHE_DIR", joinpath(@__DIR__, "cache"))
const PREVIEW_DIR = get(ENV, "APJ_PREVIEW_DIR", joinpath(@__DIR__, "preview"))

# Typography at print size, in points.
const FS_LABEL = 10.0   # axis + colorbar labels
const FS_TICK  = 9.0    # tick labels
const FS_TEXT  = 9.0    # legends, panel tags, annotations
const FS_MIN   = 8.0  # Minimum text size; fit the layout around it.

# Stroke widths, in points.
const LW_SPINE = 1.2;  const LW_TICK = 1.2;  const LW_MINOR = 0.8
const TL_MAJOR = 5.0;  const TL_MINOR = 3.0
const LW_CURVE = 1.8;  const LW_THIN  = 1.2;  const LW_REF = 1.0
const LW_MARKER_STROKE = 0.8  # Open-marker outline.
const ROW_GAP  = 4.0;  const COL_GAP  = 6.0

# Legend position is normalized to the available axis space.
const SPECTRA_LEGEND_STYLE = (position = (0.55, 0.0), nbanks = 1)
const RESOLUTION_SPECTRA_LEGEND_STYLE = merge(SPECTRA_LEGEND_STYLE, (position = (0.055, 0.0),))
const HIGH_RES_SPECTRA_KN = (0.92, 1800.0)
const SPECTRA_TAIL_BOUNDARY_STYLE = (color=:gray55, linewidth=0.65, linestyle=:dash)
const SPECTRA_TAIL_MARKER_STYLE = (markersize=2.6,)
const MARKER_SZ = 6.0                      # convergence markers

# Shared channel colors.
const OI = (black = "#000000", orange = "#E69F00", skyblue = "#56B4E9", green = "#009E73",
            yellow = "#F0E442", blue = "#0072B2", vermilion = "#D55E00", purple = "#CC79A7")
const C_OHMIC   = OI.vermilion        # η J²
const C_VISC    = OI.green            # Φ_visc
const C_TOTAL   = OI.black            # η J² + Φ_visc
const C_COOL    = OI.blue             # n_e n_H Λ
const C_UNIFORM = "#B8860B"           # uniform volume heating (dark goldenrod, dashed)
const C_REF     = "#7F7F7F"           # ratio = 1, β = 1, equilibria (dashed)
const C_BAND    = (:black, 0.15)  # Dispersion shading.
# Cold/hot references mark peaks of the final volume-weighted temperature PDF.
const C_COLD    = OI.blue             # cold-phase peak of the T-PDF
const C_HOT     = OI.vermilion        # hot-phase peak of the T-PDF

const C_HALPHA  = "#EFD0E1"
const C_HALPHA_LABEL = "#8A2E62"

const CONV_SLOT = :double
const CONV_LAYOUT = (
    single = (width = COL_W,  aspect = 0.62, header = :short,  decor_w = 52.0),
    double = (width = TEXT_W, aspect = 0.45, header = :header, decor_w = 78.0),
)
const CONV_FRACTION_STYLE = (
    limits = (0.0, 1.0),
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    minor_ticks = [0.1, 0.3, 0.5, 0.7, 0.9],
    top_gap = ROW_GAP + 8.0,
    label_position = (0.04, 0.08),
    label_align = (:left, :bottom),
)
const CONV_FRACTION_FULL_STYLE = CONV_FRACTION_STYLE



# Line styles distinguish categories; ordered series use color.
const LS_DATA    = :solid
const LS_REF     = :dash              # reference lines (ratio = 1, β = 1, equilibria)
const LS_UNIFORM = :dash              # uniform volume heating (a prescribed rate)
const LS_CHANNEL = :dot               # a single dissipation channel resolved out of a total

# Clip the light end of the ordered colormap for visibility on white.
const SERIES_CMAP, SERIES_CRANGE = :batlow, (0.0, 0.85)
function series_colors(n::Integer)
    g  = cgrad(SERIES_CMAP)
    ts = n <= 1 ? [first(SERIES_CRANGE)] : range(SERIES_CRANGE...; length = n)
    return [g[t] for t in ts]
end

"""Fade the first `frac` of a sequential color ramp to white."""
function white_anchored(name; frac::Real = 0.14)
    cols = collect(Makie.to_colormap(name))
    k    = max(2, round(Int, frac * length(cols)))
    for i in 1:k
        w = (k - i + 1) / k          # 1 at the foot → 0 where it splices back in
        cols[i] = Makie.Colors.weighted_color_mean(w, Makie.Colors.RGBA{Float32}(1, 1, 1, 1),
                                                   Makie.Colors.RGBA{Float32}(cols[i]))
    end
    return cgrad(cols)
end

function black_anchored(name; frac::Real = 0.14)
    cols = collect(Makie.to_colormap(name))
    k = max(2, round(Int, frac * length(cols)))
    for i in 1:k
        w = (k - i + 1) / k
        cols[i] = Makie.Colors.weighted_color_mean(w, Makie.Colors.RGBA{Float32}(0, 0, 0, 1),
                                                   Makie.Colors.RGBA{Float32}(cols[i]))
    end
    return cgrad(cols)
end
const C_DENSITY_BG = :black
const DENSITY_AXIS_STYLE = (backgroundcolor=C_DENSITY_BG,
    xtickcolor=:white, ytickcolor=:white, xminortickcolor=:white, yminortickcolor=:white)
const EMISSION_MAP_STYLE = (
    slice_padding = (6, 15, 6, 6),  # Leave room for the upper-limit labels at the right edge.
    slice_limits = (1e-28, 1e-25),  # erg s⁻¹ cm⁻³, fixed for both bands and all snapshots
    slice_halpha = cgrad(["#000000","#32163E","#671C56","#A12160","#D02650",
                          "#ED4B41","#FB865E","#FFC39A","#FFE5CA"]),
    slice_xray = cgrad(["#000000","#07132C","#0A2D61","#0855A3","#0E82D9",
                        "#31AEFB","#68D3FF","#9DE6FF","#CEF3FF"]),
    sb_halpha = cgrad(["#000000","#2C1833","#6B397D","#AA66C2","#E8A6FD","#FBECFF"]),
    sb_xray = cgrad(["#000000","#022237","#01527E","#0888CC","#87C4FE","#E8F2FE"]),
    sb_quantiles = (0.40, 0.998),
)
const C_DENSITY_MEAN = :white
const C_DENSITY_CONTOUR = OI.skyblue
const C_DENSITY_REF = "#A0A0A0"
const LS_COLD_CONTOUR = :solid
const DENSITY_FIT_STYLE = (color = :white, linewidth = LW_CURVE, linestyle = :dash)
const DENSITY_LEGEND_STYLE = (position = :lt, framevisible = false,
                             labelcolor = :white, backgroundcolor = (:black, 0.8))

const RES_MARKERS = [:circle, :rect, :utriangle, :diamond, :star5]
res_marker(k::Integer) = RES_MARKERS[mod1(k, length(RES_MARKERS))]

# Resolution keys remain fixed when a figure omits a mesh.
const RESOLUTIONS = (128, 256, 512, 1024, 2048)
const RES_COLORS = series_colors(length(RESOLUTIONS))
function resolution_style(N::Integer)
    i = findfirst(==(N), RESOLUTIONS)
    i === nothing && error("No publication style defined for resolution $N")
    return (color = RES_COLORS[i], marker = res_marker(i))
end

# White marker centers distinguish restart runs over lines and error bars.
const HIGH_RES_SPECTRA_COLORS = Dict(512 => resolution_style(512).color,
                                     1024 => only(series_colors(1)), 2048 => OI.vermilion)

conv_marker_style(color, restarted::Bool) =
    (color = restarted ? :white : color, strokecolor = color,
     strokewidth = restarted ? LW_MARKER_STROKE : 0.0)

# Ohmic and viscous maps share their colormap and color range.
# Diverging maps are centered in log space on the relevant physical ratio.
const CMAP = (
    rho    = Reverse(:grays),
    T      = Reverse(:roma),
    beta   = Reverse(:managua),
    heat   = :magma,  # Ohmic and viscous channels share this map.
    ratio  = :vik,              # Q/(n_e n_H Λ) (diverging about 1)
    pressure = :batlow,
    cellfrac = black_anchored(:magma))

const CRANGE = (rho    = (1.0e-2, 1.0e2),         # ρ/ρ0
                T      = (1.0e-3, 1.0e2),         # T/T0
                beta   = (1.0e-2, 1.0e2),         # β                — symmetric about 1
                heat   = (1.0e-27, 1.0e-22),  # Ohmic and viscous rates, erg cm⁻³ s⁻¹.
                ratio  = (1.0e-3, 1.0e3),         # Q/(n_e n_H Λ)    — symmetric about 1
                cellfrac = (1.0e-7, 2.0e-1))  # Bin occupancy as a fraction of all cells.
                                                  # Histogram colors use fractions of all cells, including clipped cells in the denominator.

# Shared display limits. Conditional-mean ratios and cell distributions use different ranges.
"""Return limits padded by `pad` decades beyond the labeled decade range."""
pad_decades(a::Integer, b::Integer; pad::Real = 0.35) = (10.0^(a - pad), 10.0^(b + pad))

# Decade ranges include padding to keep tick labels inside the frame.
const LIMITS = (T       = (6.0e-3, 6.0e1),  # T/T0; physical limits are converted through the run reference T0.
                                                 # Temperature limits are fixed in kelvin and converted through the run reference T0.
                T_profile = (6.0e-3, 7.0e1),    # Slightly more room beyond the hot peak
                pdf     = pad_decades(-4,  1),   # df/dlog10T  1.5e-6 … 1.7e1 (far tail clipped)
                rho     = pad_decades(-2,  2; pad = 0.6),
                Ms      = (10.0^-1.9, 10.0^1.9),  # Sonic Mach number.
                vA      = pad_decades(-1,  1),  # v_A/c_s0.
                                                 # The upper dispersion band at high temperature is clipped by this display limit.
                beta    = (10.0^-2.1, 10.0^3.9),  # Plasma beta.
                                                 # Early-time high-beta dispersion extends above the displayed range.
                rate    = pad_decades(-26, -21),  # Mean volumetric rates, erg cm⁻³ s⁻¹.
                ratio   = (10.0^-3.7, 10.0^2.7),  # Conditional mean of cell heating/cooling ratios.
                heating_joint = pad_decades(-28, -22),  # cgs rates on both correlation axes.
                pratio  = pad_decades(-4,  2),  # Cell heating/cooling ratio distribution.
                                                 # Cell distributions retain wider tails than their conditional means.
                kn      = (0.92, 450.0),  # kL/(2π) for the 512³ spectra suite.
                                                 # The wavenumber range covers the 512³ suite.
                Ek      = pad_decades(-1,  1),   # k^5/3 E(k)  2.3e-1 … 1.9e1
                Mk      = (10.0^-3.15, 10.0^0.12), # Compensated magnetic energy per unit wavenumber.
                eta     = (10.0^-4.35, 10.0^-1.6),
                eta_n   = pad_decades(-5, -2),  # Resistivity for the numerical-dissipation figure.
                res     = (9.0e1, 1.45e3),  # Linear mesh resolution.
                diss_eq = (0.15, 1.5),  # Q_total / injection power.
                diss_conv = (10.0^-2.35, 10.0^0.35),
                diss    = pad_decades(-1, 0),
                                                 # Shared injection-normalized dissipation range for convergence and history plots.
                Ms_V    = (0.0, 20.0),  # Volume-weighted sonic Mach number.
                cool_net = (-2.4, 2.4),  # Signed net thermal-source power / injection power.
                                                 # The initial net-cooling excursion is outside this display range.
                T_K     = (4.5e2, 6.0e7),  # Cooling-curve temperature in kelvin.
                Lam     = pad_decades(-26, -18),  # Cooling function, erg cm³ s⁻¹.
                tcool   = pad_decades(-3,  2))  # Cooling time at reference density, Myr.
                                                 # The hottest table nodes leave the cooling-time range inside the modified cooling branch.

# Quantity labels and physical units. Cooling uses n_e n_H Lambda.
const LBL = (
    T      = L"T / T_0",
    rho    = L"\rho / \rho_0",
    beta   = L"\beta",
    Ms     = L"\mathcal{M}_s",
    vA     = L"v_{\mathrm{A}} / c_{s,0}",
    pdf    = L"\mathrm{d}f / \mathrm{d}\log_{10} T",
    ohm    = L"\eta J^2",
    visc   = L"\Phi_{\mathrm{visc}}",
    tot    = L"\eta J^2 + \Phi_{\mathrm{visc}}",
    q_eta  = L"q_\eta",
    q_nu   = L"q_\nu",
    q_tot  = L"q_\eta + q_\nu",
    cool   = L"n_e n_{\mathrm{H}} \Lambda",
    heat_u = L"\Gamma_{\mathrm{unif}}",
    rateV  = L"\langle q \rangle_V\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    rateM  = L"\langle q \rangle_M\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    fracV  = L"\langle q / (n_e n_{\mathrm{H}} \Lambda) \rangle_V",
    fracM  = L"\langle q / (n_e n_{\mathrm{H}} \Lambda) \rangle_M",
    Qc     = L"Q_{\mathrm{c}} \equiv n_e n_{\mathrm{H}} \Lambda",
    rateunit = L"\langle Q \rangle\ \mathrm{in}\ \mathrm{erg\,cm^{-3}\,s^{-1}}",
    ratio  = L"Q / (n_e n_{\mathrm{H}} \Lambda)",
    ratioT = L"(q_\eta + q_\nu) / (n_e n_{\mathrm{H}} \Lambda)",
    ohmR   = L"\eta J^2 / (n_e n_{\mathrm{H}} \Lambda)",
    viscR  = L"\Phi_{\mathrm{visc}} / (n_e n_{\mathrm{H}} \Lambda)",
    heatcgs = L"[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    ohm_cgs = L"q_\eta\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    visc_cgs = L"q_\nu\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    cool_cgs = L"n_e n_{\mathrm{H}} \Lambda\;[\mathrm{erg\,cm^{-3}\,s^{-1}}]",
    Lam_eq  = L"\Lambda_{\mathrm{eq}}(P_0) \propto (T/T_0)^2",
    Peq     = L"P / P_0",
    isobar  = L"\rho \propto T^{-1}\;(\mathrm{isobaric})",
    Mtarget = L"\mathcal{M}_s = 0.25",
    T0mark  = L"T_0",
    Tcut    = L"T_{\mathrm{cut}}",
    halpha  = L"\mathrm{H}\alpha",
    mean_of_ratios = L"\langle \cdot \rangle_V",
    k      = L"k L / 2\pi",
    Ek     = L"k^{5/3} E(k)",
    Mk     = L"k^{5/3} M(k)",
    eta    = L"\eta \; (= \nu)",
    N      = L"N",
    eta_num = L"\eta_{\mathrm{num}} \propto (\Delta x/L)^{4/3}",
    eta_track = L"\eta \propto (\Delta x/L)^{4/3}",
    Lam    = L"\Lambda(T)\;[\mathrm{erg\,cm^{3}\,s^{-1}}]",
    T_K    = L"T\;[\mathrm{K}]",
    tcool  = L"t_{\mathrm{cool}}\;[\mathrm{Myr}]",
    xy     = L"\ell\,/\,L",
    x      = L"x / L",
    y      = L"y / L",
    cellfrac = L"\mathrm{cell\ fraction\ per\ bin}",
    diss   = L"Q / \dot{E}_{\mathrm{inj}}",
    dissO  = L"Q_{\eta} / \dot{E}_{\mathrm{inj}}",
    dissV  = L"Q_{\nu} / \dot{E}_{\mathrm{inj}}",
    dissT  = L"Q_{\mathrm{tot}} / \dot{E}_{\mathrm{inj}}",
    chi_ha  = L"\chi_{\mathrm{H}\alpha}",
    time     = L"t / t_{\mathrm{eddy}}",
    Ms_V     = L"\langle \mathcal{M}_s \rangle_V",
    # Edot_cool is the signed net thermal-source power, including applied heating.
    cool_net = L"\dot{E}_{\mathrm{cool}} / \dot{E}_{\mathrm{inj}}",
    # Math mode keeps the arrow in the bundled mathematical font.
    saturated = L"\mathrm{averaging\ window}\;\rightarrow",
)

"""Format time in eddy units with one decimal place."""
function t_label(t_eddy)
    s = @sprintf("%.1f", t_eddy)          # bound first: an L-string cannot nest a quoted format
    return L"t = %$(s)\,t_{\mathrm{eddy}}"
end

"""Format a cubic mesh resolution for legends."""
res_label(n::Integer) = L"%$(Int(n))^3"

"""Format resistivity in scientific notation; values below 1e-7 use the ideal-MHD label."""
function eta_label(eta::Real)
    (!isfinite(eta) || eta < 0) && return L"\eta = \mathrm{n/a}"
    # Zero diffusivity is ideal MHD; values at the parameter-reader floor share that label.
    eta < 1e-7 && return L"\mathrm{Ideal}"
    e = floor(Int, log10(eta))
    m = eta / 10.0^e
    ms = @sprintf("%g", round(m; digits = 2))
    return isapprox(m, 1.0; atol = 5e-2) ? L"\eta = 10^{%$e}" :
                                           L"\eta = %$(ms)\times 10^{%$e}"
end

# Temperature energetics display limits; all additive powers remain in the cache.
const ENERGETICS_PANEL_LEGEND = (position = :lt, nbanks = 1, margin = (54, 3, 3, 3))
const ENERGETICS_STYLE = (
    height = 0.93MAX_H, panel_height = 0.23MAX_H,
    padding = (6, 12, 2, 8), single_height = 0.38MAX_H,
    xlims = LIMITS.T, cold_xlim_K = (6000.0, 40000.0),
    cold_ticks_K = [8000.0,10000.0,20000.0,30000.0],
    power_ylim = (1e40, 1e46), ratio_ylim = (1e-2, 1e2),
    cold_ratio_ylim = (0.0, 2.0),
    peak = (color = C_REF, linestyle = :dot, linewidth = LW_REF),
    reference = (color = C_REF, linestyle = LS_REF, linewidth = LW_REF),
    window = C_HALPHA,
    halpha_label_y = 0.965,
    halpha_label = (align = (:center, :top), color = C_HALPHA_LABEL),
    power_legend = ENERGETICS_PANEL_LEGEND,
    ratio_legend = ENERGETICS_PANEL_LEGEND,
    # Only the top panel divides bin-integrated power by temperature-bin dex width.
    # The other panels show power/cooling and power/mass.
    labels = (L"\mathrm{d}Q/\mathrm{d}\log_{10}(T/T_0)\;[\mathrm{erg\,s^{-1}\,dex^{-1}}]",
              L"Q/L",
              L"Q/M\;[\mathrm{erg\,g^{-1}\,s^{-1}}]"),
    xlabel = LBL.T, distribution_label = L"p\;[\mathrm{dex^{-1}}]",
    channels = (("eta", LBL.ohm, C_OHMIC, LS_DATA),
                ("nu", LBL.visc, C_VISC, LS_DATA),
                ("tot", LBL.tot, C_TOTAL, LS_DATA)),
    extra_power = (("rad", LBL.cool, C_COOL, LS_DATA),
                   ("bg", LBL.heat_u, C_UNIFORM, LS_UNIFORM)),
    legend_gap = ROW_GAP,
    total_legend_title = L"q=\eta J^2+\Phi_{\mathrm{visc}}",
    legend = (framevisible=false, tellheight=true, titleposition=:left,
              margin=(0,0,0,0), padding=(0,0,0,0)),
    bin_styles = (:solid, :dash, :dot),
)

const APJ_THEME = Theme(
    fontsize = FS_TEXT,
    fonts    = SERIF_FONTS,  # Bundled STIX Two Text fonts, loaded by path.
    figure_padding = 2,
    Axis = (
        spinewidth = LW_SPINE,
        xtickalign = 1, ytickalign = 1, xminortickalign = 1, yminortickalign = 1,
        xticksmirrored = true, yticksmirrored = true,
        xticksize = TL_MAJOR, yticksize = TL_MAJOR,
        xminorticksize = TL_MINOR, yminorticksize = TL_MINOR,
        xtickwidth = LW_TICK, ytickwidth = LW_TICK,
        xminortickwidth = LW_MINOR, yminortickwidth = LW_MINOR,
        xminorticksvisible = true, yminorticksvisible = true,
        xgridvisible = false, ygridvisible = false,
        xminorgridvisible = false, yminorgridvisible = false,
        xlabelsize = FS_LABEL, ylabelsize = FS_LABEL,
        xticklabelsize = FS_TICK, yticklabelsize = FS_TICK,
        xticklabelpad = 3, yticklabelpad = 3, xlabelpadding = 3, ylabelpadding = 4,
        titlevisible = false,
    ),
    Colorbar = (
        spinewidth = LW_SPINE, size = 7,
        tickalign = 1, ticksize = 4, tickwidth = LW_TICK,
        minorticksvisible = true, minortickalign = 1,
        minorticksize = 2.5, minortickwidth = LW_MINOR,
        labelsize = FS_LABEL, ticklabelsize = FS_TICK,
        labelpadding = 3, ticklabelpad = 2,
    ),
    Legend = (
        framevisible = false, backgroundcolor = :transparent, labelsize = FS_TEXT,
        patchsize = (16, 6), patchlabelgap = 4, rowgap = 0,
        padding = (2, 2, 2, 2), margin = (3, 3, 3, 3), titlesize = FS_TEXT,
    ),
    Lines   = (linewidth = LW_CURVE,),
    Scatter = (markersize = MARKER_SZ, strokewidth = 0),
    Label   = (fontsize = FS_TEXT,),
)

"""Integer-decade tick positions."""
struct IntegerTicks end
Makie.get_tickvalues(::IntegerTicks, vmin, vmax) = ceil(Int, vmin):floor(Int, vmax)

logx()   = (xscale = log10, xticks = LogTicks(IntegerTicks()), xminorticks = IntervalsBetween(9))
logy()   = (yscale = log10, yticks = LogTicks(IntegerTicks()), yminorticks = IntervalsBetween(9))
loglog() = merge(logx(), logy())

energetics_axis(logarithmic::Bool) = logarithmic ? loglog() :
    merge(logx(), (yscale=identity, yminorticks=IntervalsBetween(5)))

"""Integer-decade ticks; blank labels near limits and thin labels with `step`.
Tick marks remain at every decade."""
# Qualify Makie.superscript to avoid the Unicode helper in parameters.jl.
function decade_ticks(lims; pad = 0.35, step::Integer = 1)
    lo, hi = log10.(lims)
    step >= 1 || throw(ArgumentError("Tick label step must be positive."))
    ns   = ceil(Int, lo):floor(Int, hi)
    vals = [10.0^n for n in ns]
    # Makie needs a space for a blank rich-text label. The tolerance preserves
    # labels exactly at the requested padding despite floating-point roundoff.
    eps_pad = 1e-9
    labs = [(n - lo < pad - eps_pad || hi - n < pad - eps_pad || mod(n-first(ns),step) != 0) ?
            rich(" ") : rich("10", Makie.superscript(string(n))) for n in ns]
    return (vals, labs)
end

"""Format explicit logarithmic ticks; use plain numbers between decades."""
function few_ticks(vals)
    labs = map(vals) do v
        lv = log10(v)
        n  = round(Int, lv)
        isapprox(lv, n; atol = 1e-6) ? rich("10", Makie.superscript(string(n))) :
            rich(replace(@sprintf("%g", v), "-" => "−"))
    end
    return (collect(vals), labs)
end

"""Format explicit tick values with a Unicode minus sign."""
lin_ticks(vals) = (collect(Float64.(vals)),
                   [replace(@sprintf("%g", v), "-" => "−") for v in vals])

"""In-plane coordinate ticks, kept away from adjacent panel edges."""
const MAP_XY_TICKS = [-0.25, 0.0, 0.25]

"""Rasterized map sampling in multiples of 72 dpi. Text and axes remain vector."""
const RASTER_SCALE = 7

"""Create a figure in PDF points at the shared single- or double-column width."""
function apj_figure(width::Symbol = :single; height::Real, padding=2)
    width in (:single, :double) || error("apj_figure: width must be :single or :double, got :$width")
    w = width === :double ? TEXT_W : COL_W
    height <= MAX_H || @warn "figure height $(round(height / PT_PER_IN; digits = 2)) in exceeds " *
                             "MAX_H = $(round(MAX_H / PT_PER_IN; digits = 2)) in"
    return Figure(size = (w, height), fonts = SERIF_FONTS, fontsize = FS_TEXT,
                  figure_padding = padding)
end

"""Fit fixed axis boxes to the target page width without rescaling text or strokes."""
function fit_width!(fig, axes, target; iters::Int = 8, rtol::Real = 0.0006)
    for _ in 1:iters
        resize_to_layout!(fig)
        w = fig.scene.viewport[].widths[1]
        (w <= 0 || abs(w - target) <= rtol * target) && break
        s = target / w
        for ax in axes
            ax.width  = ax.width[]  * s
            ax.height = ax.height[] * s
        end
    end
    resize_to_layout!(fig)
    return Tuple(fig.scene.viewport[].widths)
end

const STACK_ASPECT = 0.62

const HISTORY_ASPECT = 0.50

# Minimum label spacing as a multiple of the tick font size.
const TICK_LABEL_GAP = 1.8

"""Reduce axis heights after width fitting until the figure fits MAX_H.
Return the final panel height in points."""
function cap_height!(fig, axs; iters::Int = 6, slack::Real = 1.0)
    n       = length(axs)
    h_panel = Float64(axs[1].height[])
    for _ in 1:iters
        resize_to_layout!(fig)
        h_panel = Float64(axs[1].height[])
        h_fig   = Float64(fig.scene.viewport[].widths[2])
        h_fig <= MAX_H && break
        # Iterate because shrinking axes changes tick-label and legend space.
        decor   = h_fig - n * h_panel
        h_panel = (MAX_H - slack - decor) / n
        foreach(ax -> ax.height = h_panel, axs)
    end
    resize_to_layout!(fig)
    return h_panel
end

"""Label-to-limit padding in decades. The smaller beta padding assumes beta is
the bottom panel, where its lowest label can use the x-tick-label margin."""
const LABEL_PAD = (beta = 0.05,)
label_pad(q::Symbol) = Float64(get(LABEL_PAD, q, 0.35))

"""Keep decade tick marks and thin labels to fit the final panel height.
Blank labels within `pad` decades of the limits."""
function stacked_yticks(lims; panel_h::Real, pad::Real = 0.35)
    lo, hi = log10.(lims)
    ndec   = hi - lo
    ns     = ceil(Int, lo):floor(Int, hi)
    ndec < 1.5 && return few_ticks([10.0^n for n in ns])

    vals, labs = decade_ticks(lims; pad = pad)
    stride = max(1, ceil(Int, TICK_LABEL_GAP * FS_TICK * ndec / max(panel_h, 1.0)))
    stride == 1 && return (vals, labs)
    # Use a space because Makie cannot bound an empty rich-text span.
    blank = rich(" ")
    labs  = [mod(n, stride) == 0 ? labs[i] : blank for (i, n) in enumerate(ns)]
    return (vals, labs)
end

"""Stack axes with a shared x coordinate and bottom-only x tick labels."""
function stack_axes!(gl, n::Integer; panel_h::Real, ylabels, xlabel, axis = NamedTuple())
    axs = [Axis(gl[i, 1]; height = panel_h, ylabel = ylabels[i], axis...) for i in 1:n]
    linkxaxes!(axs...)
    for ax in axs[1:end-1]
        hidexdecorations!(ax; ticks = false, minorticks = false, grid = false)
    end
    axs[end].xlabel = xlabel
    rowgap!(gl, ROW_GAP)
    return axs
end

"""Give axes a common y-tick-label allowance after data and limits are set."""
function align_ylabels!(axs)
    isempty(axs) && return 0.0
    sp = maximum(axs) do ax
        v = Makie.tight_yticklabel_spacing!(ax)
        v isa Real ? Float64(v) : Float64(ax.yaxis.attributes.ticklabelspace[])
    end
    foreach(ax -> ax.yticklabelspace = sp, axs)
    return sp
end

"""Enable or disable panel letters for all production figures."""
const PANEL_TAGS = false

"""Place a panel letter inside the axes, optionally on a translucent box."""
function panel_tag!(ax, s; pos = (0.035, 0.965), boxed::Bool = false, align = (:left, :top))
    PANEL_TAGS || return nothing
    boxed && poly!(ax, Rect2f(pos[1] - 0.018, pos[2] - 0.115, 0.155, 0.13);
                   space = :relative, color = (:white, 0.78), strokewidth = 0)
    text!(ax, pos...; text = s, space = :relative, align = align, fontsize = FS_TEXT)
    return nothing
end

"""Place an annotation in relative axis coordinates."""
function annot!(ax, pos, s; align = (:left, :top), color = :black)
    text!(ax, pos...; text = s, space = :relative, align = align,
          fontsize = FS_TEXT, color = color)
    return nothing
end

"""Draw horizontal or vertical reference lines using the shared reference style."""
refline_h!(ax, y; color = C_REF) =
    hlines!(ax, [y]; color = color, linewidth = LW_REF, linestyle = LS_REF)
refline_v!(ax, x; color = C_REF) =
    vlines!(ax, [x]; color = color, linewidth = LW_REF, linestyle = LS_REF)

"""Draw a reference curve with the shared line style."""
refcurve!(ax, x, y; color = C_REF) =
    lines!(ax, x, y; color = color, linewidth = LW_REF, linestyle = LS_REF)

"""Draw a contrasting outline behind a curve for readability over a density map."""
function halo_line!(ax, x, y; color, lw::Real = LW_CURVE, halo = :white, linestyle = LS_DATA)
    lines!(ax, x, y; color = halo, linewidth = lw + 1.4, linestyle = linestyle)
    lines!(ax, x, y; color = color, linewidth = lw, linestyle = linestyle)
    return nothing
end

"""Draw a dispersion band from finite bins before the overlaid curves."""
function scatter_band!(ax, x, lo, hi; color = C_BAND)
    keep = findall(i -> isfinite(x[i]) && isfinite(lo[i]) && isfinite(hi[i]) &&
                        lo[i] > 0 && hi[i] > 0, eachindex(x))
    isempty(keep) && return nothing
    band!(ax, Float64.(x[keep]), Float64.(lo[keep]), Float64.(hi[keep]); color = color)
    return nothing
end

"""Retain tick marks while hiding interior labels in a panel grid."""
function hidemap!(ax; left::Bool = true, bottom::Bool = true)
    left   || hideydecorations!(ax; ticks = false, minorticks = false, grid = false)
    bottom || hidexdecorations!(ax; ticks = false, minorticks = false, grid = false)
    return ax
end

"""Save a vector PDF at one point per Makie unit; report page and file size."""
function save_apj(fig, name::AbstractString; dir = FIG_DIR)
    mkpath(dir)
    path = joinpath(dir, endswith(name, ".pdf") ? name : name * ".pdf")
    save(path, fig; pt_per_unit = 1)
    w, h = fig.scene.viewport[].widths ./ PT_PER_IN
    @info "saved $(basename(path))  $(round(w; digits = 2)) × $(round(h; digits = 2)) in  " *
          "($(round(filesize(path) / 1e6; digits = 2)) MB)"
    return path
end

"""Save a raster preview for visual inspection."""
function preview_png(fig, name::AbstractString; dpi::Real = 200, dir = PREVIEW_DIR)
    mkpath(dir)
    path = joinpath(dir, endswith(name, ".png") ? name : name * ".png")
    save(path, fig; px_per_unit = dpi / 72)
    return path
end

"""Save the PDF and inspection PNG under a common product name."""
function emit(fig, name::AbstractString; fig_dir=FIG_DIR, preview_dir=PREVIEW_DIR)
    p = save_apj(fig, name; dir=fig_dir)
    preview_png(fig, name; dir=preview_dir)
    return p
end

end # _APJ_STYLE_LOADED
