# Filament Heating

[![Volume rendering of temperature, magnetic field strength, and Ohmic heating in the 2048³ simulation](media/2048_eta3e-4/filament_cover_2048_ohmic.png)](media/README.md)

This repository accompanies our paper **Current Sheets and Dissipative Heating
of Cold Gas in Multiphase Plasmas**. We use Athena++ simulations of radiatively
cooling, magnetized turbulence to study how Ohmic and viscous dissipation heat
gas at different temperatures. The code here produces the figures and numerical
measurements in the paper, as well as the synthetic emission and volume
visualizations shown below.

[Evolution movie](media/1024_eta8e-4/evolution.mp4) ·
[Interactive viewer and rendering guide](media/README.md)

## Getting started

The analysis is written in Julia. We use Julia **1.12.0**, with package versions
recorded in `Project.toml` and `Manifest.toml`. From the repository directory,
install the dependencies and run the tests with

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. test/runtests.jl
```

The tests use small synthetic datasets. Figures are drawn with CairoMakie using
the fonts in `fonts/`. The optional PDF checks use Poppler (`pdfinfo`, `pdffonts`)
and Python with Pillow.

To try the plotting code immediately, draw the two convergence figures from
the measurements stored in `production/runs.jl`:

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage plot --production --figs dissipation_convergence,numerical_dissipation
```

The PDFs will appear in `../Paper/figures/`, with PNG previews in
`production/preview/`. Run the commands below from the repository directory too.

## Simulation data and file locations

For the simulation data or reduced data used to plot the paper figures, please
contact me at [mgxnliu@umich.edu](mailto:mgxnliu@umich.edu).

The scripts expect the following directory layout. Each run directory contains
its Athena++ input file (`athinput.*`), cooling table, history file (`*.hst`),
and snapshots (`*.athdf`).

```text
parent/
├── Data/
│   ├── 1024_eta8e-4/
│   └── ...
├── Filament-Heating/
│   ├── production/cache/
│   ├── production/preview/
│   └── results/
└── Paper/figures/
```

If your data are elsewhere, set their location before running Julia:

```sh
export RECON_DATA_ROOT=/path/to/Data
```

The output locations can also be changed with `APJ_FIG_DIR`, `APJ_CACHE_DIR`,
and `APJ_PREVIEW_DIR`. Diagnostic scripts write their results under `results/`.

## Reproducing the paper figures

The figure workflow has two steps. First, the scripts read the simulation data
and save smaller HDF5 files containing the quantities needed for plotting. We
call these files caches, and store them in `production/cache/`. The plotting
scripts then read these caches to make the figures. This lets you redraw a
figure without reading the full three-dimensional simulation again.

For a complete analysis, first check the input files and estimated memory use:

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage preflight --production
```

Then run the reduction and plotting on a machine with the required memory:

```sh
julia --startup-file=no --project=. -t auto production/make_all.jl \
  --stage all --production
```

Once the caches are available, redraw the figures with

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage plot --production
```

Use `--figs` to select a plot from the table below, or a comma-separated list of
plots. For example, `--figs profiles_volume` draws the volume-weighted profiles.
Add `--force` to a reduction command when you want to recompute an existing cache.

| Paper figure | Quantity shown | Plot name |
|---|---|---|
| 1 | Cooling curve and thermal equilibria | `cooling_equilibria` |
| 2 | Snapshot maps | `snapshot_maps` |
| 3 | Volume-weighted temperature profiles | `profiles_volume` |
| 4 | Magnetic power spectra | `magnetic_spectra` |
| 5 | Numerical dissipation | `numerical_dissipation` |
| 6 | Dissipation convergence | `dissipation_convergence` |
| 7 | Volume-weighted heating and cooling | `heating_cooling_volume` |
| 8, Appendix A | Evolution of the simulation survey | `survey_history` |
| 9, Appendix B | Mass-weighted temperature profiles | `profiles_mass` |
| 10, Appendix B | Mass-weighted heating and cooling | `heating_cooling_mass` |
| 11, Appendix C | Temperature-resolved energetics | Separate command below |
| 12, Appendix D | Phase diagrams | `phase_diagrams` |

`--production` selects the runs used in the paper. Most single-run figures use
`1024_eta8e-4`, while the snapshot maps use `2048_eta3e-4`. The spectra and history
survey use the nine 512³ runs listed in `production/runs.jl`. The full plotting
command also draws the supplementary `heating_correlation.pdf` diagnostic.

Figure 11 has a separate entry point that processes the latest saved state of
the fiducial run:

```sh
julia --startup-file=no --project=. -t auto production/temperature_energetics_latest.jl \
  --run 1024_eta8e-4 --expected-grid 1024 --preflight-only
julia --startup-file=no --project=. -t auto production/temperature_energetics_latest.jl \
  --run 1024_eta8e-4 --expected-grid 1024
```

For the paper, this state is snapshot `00050` at code time `5.0`. The output is
`temperature_resolved_energetics.pdf`. This calculation also saves phase
fractions and powers integrated within temperature bins alongside its cache.

## Finding your way through the code

| Files | Purpose |
|---|---|
| `file_reader.jl`, `machine.jl` | Read Athena++ outputs and locate run directories. |
| `parameters.jl`, `field_deriver.jl` | Define physical units, cooling and heating rates, and derived fields. |
| `production/runs.jl` | Select runs and snapshots, and store the measured convergence data. |
| `production/reduce.jl`, `production/cache_io.jl` | Reduce simulation data and read the resulting HDF5 caches. |
| `production/*.jl`, `production/apj_style.jl` | Draw the paper figures and set their shared plotting style. |
| `diagnosis.jl`, `compare_spectrum.jl` | Measure velocity statistics, pressure work, history budgets, and spectra. |
| `emissivity.jl`, `emission_config.toml`, `tools/` | Calculate synthetic emission and generate its coefficient tables. |
| `paraview_export.jl`, `visualization/`, `render_steady_state.py` | Export volumes, render images and movies, and build the browser viewer. |
| `setups/` | Athena++ problem generator, cooling table, and emission-table inputs. |

The heating analysis uses the Ohmic and viscous rates saved by Athena++.
`parameters.jl` supplies the unit conversions and the applied uniform-heating
normalization. Cooling is evaluated as $n_e n_H\Lambda(T)$ using each run's
cooling table. Signed pressure work is measured separately from dissipation.
These shared definitions are used by both the paper figures and the diagnostic
scripts.

## Emission and volume visualizations

The emission scripts use density and temperature to calculate intrinsic Hα and
soft-X-ray emissivities. The coefficient tables are included in
`setups/emissivity_tables/`, and `emission_config.toml` selects the prescription.
Use the bundled tables for the paper visualizations. The [table-generation
guide](tools/README.md) explains how to regenerate them with AtomDB.

To make a visualization, `paraview_export.jl` evaluates the fields and exports
them for ParaView and the browser viewer. `render_steady_state.py` draws the
volume images and movies. Rendering uses ParaView's `pvbatch` with NumPy, Pillow,
and Matplotlib; movie encoding uses ffmpeg. The [rendering guide](media/README.md)
gives the commands for the still images, evolution movie, and interactive viewer.

The shared movie shows the `1024_eta8e-4` evolution. The viewer uses a 128³
display grid averaged from the native 2048³ `2048_eta3e-4` snapshot `00056`.
You can explore it immediately by starting a local web server:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory media/2048_eta3e-4/interactive
```

Open <http://127.0.0.1:8000/> in a WebGL2-capable browser. The controls select
fields, adjust opacity, rotate the volume, and open a spatial cutaway.
The same viewer folder can be hosted on GitHub Pages.

## Licensing

The code is released under the [BSD 3-Clause License](LICENSE). The
Athena++-derived problem generator retains its [upstream license](setups/LICENSE),
and the bundled fonts retain their [own licenses](fonts/README.md).
