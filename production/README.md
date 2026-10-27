# Paper figures

See the [repository guide](../Readme.md#reproducing-the-paper-figures) for the complete
figure map, input requirements, and commands. Run entry points from the repository
root. `make_all.jl` separates preflight, reduction, plotting, and PDF verification;
`apj_style.jl` defines the shared presentation.

`temperature_energetics_latest.jl` is a separate single-state entry point for
Figure 11. It requires the selected run's raw snapshot, input deck, cooling table,
and history. Its cache checks require matching source and input hashes.

The standard cache stores run parameters/history plus selected snapshot products.
`cache_io.jl` reads these products; plotting does not require raw volumes.
`tools/conv_point.jl` and `tools/inspect_ranges.jl` report measurements without
changing the frozen convergence table or style constants.

Default output paths remain
`../Paper/figures/`, `production/cache/`, and `production/preview/`.

