# Reproducing the paper figures

The [main guide](../Readme.md#reproducing-the-paper-figures) lists all eleven
figures in *Preferential Dissipative Heating of Cold Gas in Magnetized
Multiphase Turbulence*. Run the commands below from the repository root with
the Julia environment activated by `--project=.`.

The standard driver produces Figures 1 through 6 and 8 through 10. The combined
magnetic spectra (Figure 7) and emissivity slice (Figure 11) use the separate
commands below. All figures use the shared presentation in `apj_style.jl`.

## Standard figures

Check the available data, reduce the selected snapshots and histories, and
render the figures with

```bash
julia --project=. production/tools/preflight.jl --production
julia --project=. -t auto production/make_all.jl --production --stage all
```

Once the reductions are available, redraw these nine figures without reading
the simulation volumes with

```bash
julia --project=. production/make_all.jl --production --stage plot
```

Use `--figs` with comma-separated PDF basenames to select individual products,
for example `--figs profiles_volume,heating_cooling_volume`. Figure 2 has a
midplane-only reduction that reads the effective 2048³ grid without loading
the full volume.

```bash
julia --project=. production/make_all.jl --production --stage all --figs snapshot_maps
```

Figure 5 uses the measured convergence table in `runs.jl`. Its bottom panel
shows the Hα-window fraction of the total dissipative heating for the six
simulations at or above the sampled reference-coefficient sequence. The marker
is the ratio of the time-averaged powers. The error bar is three sample standard
deviations of the instantaneous fraction, evaluated from the paired history
samples over the same averaging interval. These error bars require the selected
runs' `run.h5` history caches as well as the table.
The six history sources are `128_eta1.3e-2`, `256_eta5e-3`, `512_eta2e-3`,
`512_eta3e-3`, `1024_eta8e-4`, and `2048_eta3e-4`. To refresh just those histories,
without reducing the field volumes, use

```bash
julia --project=. -e 'include("production/reduce.jl"); for run in ("128_eta1.3e-2", "256_eta5e-3", "512_eta2e-3", "512_eta3e-3", "1024_eta8e-4", "2048_eta3e-4"); reduce_history(run; force=true); end'
```

The grid is checked against native snapshot metadata when available. A
transferred run cache can supply its previously verified effective grid when
only the input deck and history are available.


## Figure 7: magnetic energy spectra

`combined_magnetic_spectra.jl` draws the nine-member 512³ diffusivity survey
above the five-resolution comparison. It converts each native shell's magnetic
energy to energy per unit angular wavenumber by dividing by the shell width,
then applies the `k^(5/3)` compensation and interpolates in log space.

The upper panel reads the survey snapshot caches produced by the standard
reduction. The lower panel reads one independent magnetic cache per run from
`production/cache/highres_magnetic_spectra/`.

| Run | Snapshot | Code time | Time in eddy turnover units |
|---|---|---:|---:|
| `128_eta1.3e-2` | `out2.00010` | 10.0 | 4.74 |
| `256_eta5e-3` | `out2.00010` | 10.0 | 4.74 |
| `512_eta2e-3` | `out2.00010` | 10.0 | 4.74 |
| `1024_eta8e-4` | `out2.00050` | 5.0 | 2.37 |
| `2048_eta3e-4` | `out2.00056` | 5.260000228881836 | 2.49 |

To create these five caches from the native magnetic fields, run the following
on a machine with sufficient memory for the selected resolution. Each command
creates a new file and checks the snapshot identity, effective grid, saved
time, Fourier energy normalization, and estimated memory requirement.

```bash
cache=production/cache/highres_magnetic_spectra
for run in 128_eta1.3e-2 256_eta5e-3 512_eta2e-3 1024_eta8e-4 2048_eta3e-4; do
    julia --project=. -t auto production/highres_magnetic_spectra.jl --fresh "$run" "$cache"
done
julia --project=. production/combined_magnetic_spectra.jl "$cache"
```

The last command is a cache-only rendering step. By default it requires the
estimator digest of the current source files. Transferred paper caches retain
the digest of the source revision used for their reduction. After checking
that provenance, pass its expected digest explicitly to render those caches.
The five paper caches use
`928308e66492097ff7f8f8c8d5d61eb17a6549a9859b242b0eb99f88ccad9d04`.

```bash
julia --project=. production/combined_magnetic_spectra.jl \
    production/cache/highres_magnetic_spectra \
    --estimator-hash 928308e66492097ff7f8f8c8d5d61eb17a6549a9859b242b0eb99f88ccad9d04
```

This option selects the expected provenance for plotting. The snapshot,
resolution, coefficient, array-checksum, shell-grid, and Parseval checks still
apply. It does not change the provenance stored in a cache or the checks used
when creating or reusing a reduction.

## Figure 11: Hα and soft X-ray emissivity

This figure uses the same native central plane as Figure 2. The reader loads
density and pressure from `2048_eta3e-4.out2.00056.athdf`, verifies the 2048³
grid and saved time, and evaluates the intrinsic emissivities using
`emission_config.toml` and the bundled tables. The plane is one native cell
(3.9 pc) thick. Both emission bands use a logarithmic color scale from
10⁻²⁸ to 10⁻²⁵ erg s⁻¹ cm⁻³.

```bash
map_cache=production/cache/2048_eta3e-4/emissivity_midplane/00056/map_data.h5
julia --project=. production/emission_map_data.jl \
    2048_eta3e-4 "$map_cache" 56 --slice-only \
    --expect-grid=2048 --expect-time=5.260000228881836 --reuse
julia --project=. production/appendix_emission_maps.jl \
    "$map_cache" "${APJ_FIG_DIR:-../Paper/figures}" --slice-only
```

`--reuse` validates an existing cache before using it. To redraw a plane made
with the bundled configuration, run only the second command. The output is
`emissivity_midplane.pdf`; `display.toml` records the display limits and clipping
fractions alongside it. Hα emission below 10⁴ K follows the table clamp described
in the emission configuration.

For transferred paper caches produced with the original analysis configuration,
select its recorded SHA256 digest explicitly:

```bash
julia --project=. production/appendix_emission_maps.jl \
    "$map_cache" "${APJ_FIG_DIR:-../Paper/figures}" --slice-only \
    --config-hash 3c68c0b1ba9a0a74ce3f6a688993dd331a9fdd3837903c36c2c5b6392dbec30f
```

That configuration has the same parsed values as the bundled configuration;
only its comments differ. By default, the renderer requires the bundled
configuration's digest. `--config-hash` selects the expected digest for plotting
and retains the emission-table, geometry, units, and array checks. It neither
rewrites the cache nor changes the reduction's reuse checks.

## Reported measurements

`paper_measurements.jl` reports the volume, mass, and dissipative-heating fractions
in the inclusive 8000 to 30000 K temperature window. It also reports the Ohmic and
viscous shares of heating within that window, the heating enhancements per unit
volume and mass, and the ratio of turbulent injection to domain-wide radiative
cooling. Each report describes one saved snapshot and writes `measurements.toml`
and `measurements.md` under `results/paper_measurements/RUN/`.

For the fiducial run, check the latest snapshot and memory requirement before
reducing its native cells in bounded batches:

```bash
julia --project=. production/paper_measurements.jl \
    --run 1024_eta8e-4 --expected-grid 1024 --preflight-only
julia --project=. -t auto production/paper_measurements.jl \
    --run 1024_eta8e-4 --expected-grid 1024
```

The paper uses `out2.00050` at code time `5.0`. To report its cached sums without
reading the simulation volume, use

```bash
julia --project=. production/paper_measurements.jl \
    --cache production/cache/1024_eta8e-4/temperature_energetics/00050.h5
```

The original paper cache records the reducer digest
`a6214b6780369b4ce1fb1f38e114f60f634182cc062eaf0ed1913719bf99f48d`.
When using that transferred cache, append `--code-hash` followed by this digest.
The option selects the expected source version for reporting; fresh reductions
and reuse of their caches still require the current code and unchanged inputs.
Use `--out DIRECTORY` to choose a report directory.

## Outputs and checks

The default PDF directory is `../Paper/figures/`, caches are in
`production/cache/`, and standard figure previews are in `production/preview/`.
Set `APJ_FIG_DIR`, `APJ_CACHE_DIR`, and `APJ_PREVIEW_DIR` to override these paths.
The emissivity renderer takes its output directory as its second argument.

After producing all eleven PDFs, check their dimensions and embedded fonts with

```bash
bash production/tools/verify_figures.sh
```

`test/runtests.jl` includes small synthetic tests for the spectral estimator,
paired-history statistics, and native emissivity planes. The reporting helpers
`tools/conv_point.jl` and `tools/inspect_ranges.jl` print measurements without
changing the frozen convergence table or display limits.
