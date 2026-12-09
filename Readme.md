# Filament Heating

[![Volume rendering of temperature, magnetic field strength, and Ohmic heating in the 2048³ simulation](media/2048_eta3e-4/filament_cover_2048_ohmic.png)](media/README.md)

This repository accompanies our paper **[Preferential Dissipative Heating of Cold
Gas in Magnetized Multiphase Turbulence](https://arxiv.org/abs/2612.12172)**, by Mingxuan Liu, Mateusz Ruszkowski,
Drummond B. Fielding, Philipp Kempski, and Luca Comisso. We use Athena++ simulations
of radiatively cooling, magnetized turbulence to study how Ohmic and viscous dissipation heat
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

To try the plotting code immediately, draw the numerical-dissipation figure from
the measurements stored in `production/runs.jl`:

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage plot --production --figs numerical_dissipation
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

For the maps, profiles, and heating budgets, first check the input files and
estimated memory use:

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

Use `--figs` to select a plot from the standard workflow, or a comma-separated
list of plots. For example, `--figs profiles_volume` draws the volume-weighted
profiles.
Add `--force` to a reduction command when you want to recompute an existing cache.
The combined spectra and emissivity slice have separate entry points described
in the [production guide](production/README.md).

| Paper figure | Quantity shown | Plot name |
|---|---|---|
| 1 | Cooling curve and thermal equilibria | `cooling_equilibria` |
| 2 | Snapshot maps | `snapshot_maps` |
| 3 | Volume-weighted temperature profiles | `profiles_volume` |
| 4 | Explicit and numerical dissipation versus resolution | `numerical_dissipation` |
| 5 | Dissipation convergence and the heating fraction in 8000–30000 K gas | `dissipation_convergence` |
| 6 | Volume-weighted heating and cooling | `heating_cooling_volume` |
| 7, Appendix A | Magnetic spectra for the 512³ survey and resolution comparison | `magnetic_spectra_combined` (separate entry point) |
| 8, Appendix B | Global energy balance in the 512³ survey | `survey_history` |
| 9, Appendix C | Mass-weighted temperature profiles | `profiles_mass` |
| 10, Appendix C | Mass-weighted heating and cooling | `heating_cooling_mass` |
| 11, Appendix D | Intrinsic Hα and soft-X-ray emissivity slice | `emissivity_midplane` (separate entry point) |

`--production` selects the runs used in the paper. Most single-run figures use
`1024_eta8e-4`, whose final snapshot is `out2.00050` at code time `5.0`.
Figures 2 and 11 use `2048_eta3e-4.out2.00056` at code time `5.260000228881836`.
The survey panels use the nine 512³ runs listed in `production/runs.jl`.
Figure 7 also compares five resolutions, from 128³ to 2048³, near
$\eta=\nu\simeq5\eta_{\rm ref}$.

Figure 5 includes the fraction of dissipative heating deposited in gas between
8000 and 30000 K. Its values use matched time averages of the heating in this
temperature range and in the whole domain. The central values come from
`production/runs.jl`; the error bars use paired heating histories in the six
runs' `run.h5` caches. Figure 7 uses magnetic energy per unit wavenumber,
obtained by dividing each shell's energy density by its linear wavenumber width.
Figure 11 shows a native central slice one cell (3.9 pc) thick, with both emission
bands displayed on the same logarithmic scale.

## Reproducing the reported measurements

`production/paper_measurements.jl` calculates the volume, mass, and heating
fractions in gas between 8000 and 30000 K, the Ohmic and viscous contributions,
and the ratio of injected turbulent power to radiative cooling. For the fiducial
run, check the input and memory requirements before calculating the report:

```sh
julia --startup-file=no --project=. production/paper_measurements.jl \
  --run 1024_eta8e-4 --expected-grid 1024 --preflight-only
julia --startup-file=no --project=. -t auto production/paper_measurements.jl \
  --run 1024_eta8e-4 --expected-grid 1024
```

The results are written under `results/paper_measurements/1024_eta8e-4/`.
The [production guide](production/README.md#reported-measurements) also explains
how to regenerate the report directly from a transferred measurement cache.

## Finding your way through the code

| Files | Purpose |
|---|---|
| `file_reader.jl`, `machine.jl` | Read Athena++ outputs and locate run directories. |
| `parameters.jl`, `field_deriver.jl` | Define physical units, cooling and heating rates, and derived fields. |
| `production/runs.jl` | Select runs and snapshots, and store the measured convergence data. |
| `production/reduce.jl`, `production/cache_io.jl` | Reduce simulation data and read the resulting HDF5 caches. |
| `production/*.jl`, `production/apj_style.jl` | Draw the paper figures and set their shared plotting style. |
| `production/paper_measurements.jl`, `production/temperature_energetics_*.jl` | Calculate the phase fractions and energy budgets reported in the paper. |
| `production/tools/conv_point.jl` | Measure convergence statistics from simulation histories. |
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

The shared 24-second movie shows the `1024_eta8e-4` evolution followed by a
rotation through the final state. The viewer uses a 512³ display grid averaged
from the native 2048³ `2048_eta3e-4` snapshot `00056`.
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
