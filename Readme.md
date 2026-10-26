# Filament Heating

Analysis and visualization code for **Current Sheets and Dissipative Heating of
Cold Gas in Multiphase Plasmas**, by Mingxuan Liu and collaborators. This repository
contains the scripts behind the figures and numerical measurements in the
October 25, 2026 manuscript, together with the production movie and interactive
volume viewer.

The analysis measures saved Ohmic and viscous heating in radiatively cooling
MHD simulations. `production/` contains the paper plots and their reductions.
The shared readers, units, and numerical kernels remain at the repository root.
The directory layout and scientific calculations are preserved from the working
analysis repository. Exploratory emission campaigns, obsolete setup material,
private drafting files, logs, and simulation outputs are excluded.

[![Density, temperature, plasma beta and Hα](media/2048_eta3e-4/four_fields.png)](media/README.md)

[Download the 1024³ evolution movie](media/1024_eta8e-4/evolution.mp4) ·
[Interactive viewer instructions](media/README.md)

## Install

Use Julia **1.12.0**, the version recorded in `Manifest.toml`. Run commands from
this repository's root directory. Keep the supplied manifest rather than updating
packages when reproducing the paper.

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=. test/runtests.jl
```

The default tests use synthetic inputs and the small included Figure 11 archive.
The separate `temperature_energetics_physics.jl` checks require run inputs and
are not part of this default command. See [validation](docs/VALIDATION.md).

Figure rendering uses CairoMakie and the bundled fonts. Mechanical PDF checks
also use Poppler (`pdfinfo`, `pdffonts`) and Python with Pillow. The optional
emissivity-slice plot needs NumPy, SciPy, h5py, and Matplotlib. Native 3-D rendering
needs ParaView's `pvbatch` Python and ffmpeg with H.264 support; opening the
existing viewer or playing the movie needs neither Julia nor ParaView.

## Data and output locations

Simulation data are available from Mingxuan Liu (mgxnliu@umich.edu) upon reasonable
request, as stated in the manuscript. This repository does not contain the raw
simulation volumes or the complete reduced-cache collection. Request the relevant
run directories or paper caches before attempting a full rebuild.

The existing layout is retained:

```text
parent/
├── Data/<run>/              # athinput, cooling table, history and .athdf files
├── Filament-Heating/        # this repository
│   ├── production/cache/   # reduced HDF5 products, ignored by Git
│   ├── production/preview/ # rendered PNGs, ignored by Git
│   └── results/            # diagnostic products, ignored by Git
└── Paper/figures/           # paper PDFs
```

Each run needs its own input deck, matching cooling table, history, and selected
snapshots. The reader resolves uniform refinement from HDF5 metadata and rejects
mixed-level AMR. A run name alone does not establish its physical parameters.

For another data location, use the existing overrides:

```sh
export RECON_MACHINE=local
export RECON_DATA_ROOT=/absolute/path/to/Data
# Optional output overrides:
export APJ_FIG_DIR=/absolute/path/to/Paper/figures
export APJ_CACHE_DIR=/absolute/path/to/reduced-caches
export APJ_PREVIEW_DIR=/absolute/path/to/previews
```

The prepared owner checkout has an ignored `local.env` file pointing to the
existing research data and paper directory. `source local.env` activates those
paths. It is not part of a public clone. Tests and validation renders use separate
temporary/output directories.

## Reproduce the figures

Two figures can be drawn immediately from the measured convergence table included
in `production/runs.jl`:

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage plot --production --figs dissipation_convergence,numerical_dissipation
```

Figure 11 can also be redrawn immediately from the small, immutable paper archive:

```sh
julia --startup-file=no --project=. scripts/render_paper_energetics.jl
```

This command checks the exact archive checksum and identity, preserves its original
source hashes, and writes its numerical measurements under `results/`. See the
[archive notes](reference/temperature_energetics/README.md). It does not perform
a new reduction.

With the complete paper caches installed under `production/cache/`, render the
eleven figures handled by the main driver:

```sh
PAPER_FIGURES=cooling_equilibria,snapshot_maps,profiles_volume,magnetic_spectra,numerical_dissipation,dissipation_convergence,heating_cooling_volume,survey_history,profiles_mass,heating_cooling_mass,phase_diagrams
julia --startup-file=no --project=. -t auto production/make_all.jl \
  --stage plot --production --figs "$PAPER_FIGURES"
```

The default driver also offers `heating_correlation.pdf`, a supporting diagnostic
that is not a numbered figure in this manuscript. Figure 11 has its separate
entry point above; it is not part of the main driver's default build.

| Paper figure | Output PDF | Source |
|---|---|---|
| 1 | `cooling_equilibria.pdf` | `production/cooling_equilibria.jl` |
| 2 | `snapshot_maps.pdf` | `production/snapshot_maps.jl` |
| 3 | `profiles_volume.pdf` | `production/profiles.jl` |
| 4 | `magnetic_spectra.pdf` | `production/magnetic_spectra.jl` |
| 5 | `numerical_dissipation.pdf` | `production/dissipation_convergence.jl` |
| 6 | `dissipation_convergence.pdf` | `production/dissipation_convergence.jl` |
| 7 | `heating_cooling_volume.pdf` | `production/profiles.jl` |
| 8, Appendix A | `survey_history.pdf` | `production/survey_history.jl` |
| 9, Appendix B | `profiles_mass.pdf` | `production/profiles.jl` |
| 10, Appendix B | `heating_cooling_mass.pdf` | `production/profiles.jl` |
| 11, Appendix C | `temperature_resolved_energetics.pdf` | `production/temperature_energetics_latest.jl` |
| 12, Appendix D | `phase_diagrams.pdf` | `production/phase_diagrams.jl` |

Figure 2 uses the latest eligible `2048_eta3e-4` midplane. The other single-run
figures use `1024_eta8e-4`; the spectrum and history survey use the nine 512³ runs
listed in `production/runs.jl`. The final fiducial state is snapshot 00050 at code
time 5.0. Appendix C uses that state alone.

**Available-input limits.** At extraction, the owner's local files lacked the
2048³ slice cache/raw snapshot for Figure 2 and eight of the nine spectrum caches
for Figure 4. The public source supports these figures, but the saved PDFs do not
supply their numerical inputs. These two figures were not claimed as complete
local reproductions. The available owner caches were copied into the ignored
cache directory for local use, not silently substituted with development runs.

## Reduce raw inputs

Check availability and memory before reduction:

```sh
julia --startup-file=no --project=. production/make_all.jl \
  --stage preflight --production --figs "$PAPER_FIGURES"
```

On a suitable compute machine, `--stage all --force` recomputes reductions and
renders the selected products. `--stage plot` reads caches even when `--force`
is supplied. Full-volume 1024³ reductions are substantial; use the preflight
estimates and keep FFTW plans single-threaded as implemented.

```sh
julia --startup-file=no --project=. -t auto production/make_all.jl \
  --stage all --force --production --figs "$PAPER_FIGURES"
```

The 2048³ map has a bounded midplane route:

```sh
julia --startup-file=no --project=. -t auto production/make_all.jl \
  --stage all --production --figs snapshot_maps --force
```

For a new, latest-state Figure 11 calculation:

```sh
julia --startup-file=no --project=. -t auto production/temperature_energetics_latest.jl \
  --run 1024_eta8e-4 --expected-grid 1024 --preflight-only
julia --startup-file=no --project=. -t auto production/temperature_energetics_latest.jl \
  --run 1024_eta8e-4 --expected-grid 1024
```

This selects the unique latest saved HDF5 time. To reproduce the manuscript,
the selected state must be 00050/time 5.0; later data would produce a new result.
The reducer streams bounded MeshBlock batches and merges additive powers,
mass, and volume before forming ratios. It never averages states in time.

Comment cleanup changes source-byte hashes. Use fresh campaign/export directories
for new work. Do not relabel old caches with new hashes. The normal energetics
loader still rejects mismatched code; the checksummed paper-archive command is a
separate, fixed-input replay. Other production caches have less comprehensive
schema/input checks, so recompute them after scientific changes.

The copied Slurm scripts are examples from the owner's environment. They require
the owner's `~/setup` files and allocations. The ApJ wrapper explicitly uses
`--account=TG-PHY260428`; the dedicated Figure 11 script retains the owner's
`TG-PHY250146` exception. Other users must supply their own authorized account and
site configuration. No cluster job is submitted by installation or tests.
Consult the current [Stampede3 guide](https://docs.tacc.utexas.edu/hpc/stampede3/)
before adapting these examples; stored settings are not a statement of live queue
limits or allocation availability.

## Measurements and supplementary analysis

[The numerical-source map](docs/REPRODUCIBILITY.md) connects the manuscript's
reported quantities to their arrays, estimators, and supporting scripts.
`diagnosis.jl` is retained for RMS velocities and signed pressure-work measurements;
`compare_spectrum.jl` supports the history tables and spectral comparisons.
They share the production numerical kernels but generate diagnostic reports.

The temperature-resolved archive report gives the exact instantaneous phase
fractions and bin-integrated power ratios. `production/tools/conv_point.jl`
prints remeasured history rows for review; it does not replace the frozen
`CONVERGENCE_RUNS` table automatically. The numerical diffusivity thresholds in
the paper are heuristic spectral comparisons, not an automated fit in this code.

For the qualitative emissivity slice used in the discussion:

```sh
julia --startup-file=no --project=. scripts/export_emissivity_slice.jl 512_eta2e-3 10
python3 scripts/plot_emissivity_slice.py
```

The default output is `results/emission/512_eta2e-3/slices/`. The required small
emissivity tables are bundled. Regenerating them is optional and needs AtomDB
3.0.9 through `tools/make_emissivity_tables.jl`; see [table generation](tools/README.md).

The main scientific conventions are retained in the source: cooling uses
`n_e n_H Λ`, heating uses the saved in-situ Ohmic/viscous fields, and the historical
applied thermostat factor remains explicit. Pressure work is signed and separate
from dissipation. Volume means, mass means, means of cell ratios, and ratios of
integrated powers are distinct. History error bars describe ±3σ temporal scatter.
The Hα selection is inclusive from 8000 to 30000 K; emissivity coefficients clamp
below 10000 K, which limits interpretation of the synthetic Hα emission.

## Movie and interactive volume

The included movie shows the `1024_eta8e-4` evolution at 2880 × 2160 pixels,
30 frames/s for 30 seconds. The interactive viewer uses 128³ display cells derived
from the native 2048³ `2048_eta3e-4` snapshot 00056. It offers six field toggles
and a labelled cutaway. Display opacity is illustrative, and temporal movie
dissolves blend images rather than physical states.

GitHub README rendering does not execute the viewer's JavaScript. Serve the
included files locally or publish the same folder with GitHub Pages:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory media/2048_eta3e-4/interactive
```

Open <http://127.0.0.1:8000/> in a WebGL2-capable browser. The movie is linked as a
download above; an ordinary repository MP4 link is not promised to render as an
inline README player. A tagged GitHub Release can distribute the MP4 and a ZIP
of the viewer. The prepared local checkout includes `dist/interactive.zip` for
that purpose. See [media documentation](media/README.md) for verified asset
identities, rendering commands, and GitHub's current hosting limits.

## Provenance and licensing

This is a new repository, extracted from working revision
`d7c1a3340934ff8ec5a7f50f3281b68f1a84109a` on 2026-10-26. It does not inherit
the private repository's Git history. [Source provenance](docs/source_manifest.json)
records original and cleaned file hashes; [validation](docs/VALIDATION.md) records
the checks and limitations. The maintained problem generator and two historical
audit reports are included because the energetics reducer hashes them as reference
provenance. This is not a complete Athena++ simulation-source distribution.

The authors have not yet selected a license for their original analysis code or
media. Public visibility alone does not grant an open-source license. Bundled
fonts retain their upstream license and copyright notices in `fonts/`; dependencies
retain their own licenses. No paper DOI, release DOI, public repository URL, or
data-download URL is asserted before publication. The manuscript's old repository
link should be updated when the new repository is published.
