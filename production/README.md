# Paper figures

See the [repository guide](../Readme.md#reproduce-the-figures) for the complete
figure map, input requirements, and commands. Run entry points from the repository
root. `make_all.jl` separates preflight, reduction, plotting, and PDF verification;
`apj_style.jl` defines the shared presentation.

`temperature_energetics_latest.jl` is a separate single-state entry point for
Figure 11. Its reducer and source-hash checks remain unchanged. The fixed paper
archive can be rendered with `scripts/render_paper_energetics.jl` without new data.

The standard cache stores run parameters/history plus selected snapshot products.
`cache_io.jl` reads these products; plotting does not require raw volumes.
`tools/conv_point.jl` and `tools/inspect_ranges.jl` report measurements without
changing the frozen convergence table or style constants.

The [numerical-source map](../docs/REPRODUCIBILITY.md) records selections,
weighting, uncertainties, and available-input limits. Default output paths remain
`../Paper/figures/`, `production/cache/`, and `production/preview/`.

