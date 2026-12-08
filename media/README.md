# Movies and volume visualizations

We use these visualizations to show the geometry and evolution of the cold gas,
magnetization, and dissipative heating in our simulations. You can view the
finished products directly or use the commands below to generate them from the
simulation outputs. Run commands from the repository root.

## View the shared products

| Product | Simulation and snapshot | Display |
|---|---|---|
| [Evolution movie](1024_eta8e-4/evolution.mp4) | `1024_eta8e-4`, `out2.00000` through `out2.00050` | Native 1024³ rendering, 2880 × 2160 pixels, 24 seconds (720 frames at 30 frames/s) |
| [Four-field image](2048_eta3e-4/four_fields.png) | `2048_eta3e-4`, `out2.00056` | Native 2048³ rendering |
| [Interactive viewer](2048_eta3e-4/interactive/) | `2048_eta3e-4`, `out2.00056` | 512³ display cells averaged from the native 2048³ grid, with four native cells per display cell along each axis |

The shared movie follows temperature evolution from a fixed camera for the first
12 seconds, then orbits the final snapshot through the four fields for 12 seconds.
Its temporal transitions blend rendered images. The rendering settings and frame
sequence are recorded in `render.json` and `movie_timeline.json` beside the MP4.

Download the MP4 and open it in a video player. To use the interactive viewer,
start a local web server:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory media
```

Open <http://127.0.0.1:8000/2048_eta3e-4/interactive/> in a WebGL2-capable browser.
The controls select fields, adjust opacity, rotate and zoom the view, and cut away
part of the volume. The same folder can be served from a static website.

## Prepare the data and software

Set up Julia using the [main README](../Readme.md#getting-started). Place each run's
Athena++ snapshots and input deck in its data directory, then set the data root:

```sh
export RECON_MACHINE=local
export RECON_DATA_ROOT=/absolute/path/to/Data
```

The exporter reads density, pressure, magnetic field, and the saved Ohmic and
viscous heating fields. It calculates Hα emissivity using `emissivity.jl`,
`emission_config.toml`, and the supplied tables in `setups/emissivity_tables/`.
These tables are ready to use. The [table-generation guide](../tools/README.md)
explains how to regenerate them or explore a different emission prescription.

Native rendering uses ParaView's `pvbatch` with NumPy, Pillow, and Matplotlib
available in its Python environment. Movie encoding uses `ffmpeg` with libx264.
Run native exports and rendering on a machine with memory and storage appropriate
to the simulation resolution. The export's `plan` stage prints its array-storage
and per-worker memory estimates before reading the volume.

## Generate the still images and viewer

The shared image and viewer use snapshot `2048_eta3e-4.out2.00056.athdf`.
The example below uses the same native snapshot and builds a smaller 128³ viewer.
First create an export plan:

```sh
STILL_EXPORT=results/volume-2048
julia --startup-file=no --project=. paraview_export.jl 2048_eta3e-4 \
  --snapshot "$RECON_DATA_ROOT/2048_eta3e-4/2048_eta3e-4.out2.00056.athdf" \
  --out "$STILL_EXPORT" --piece-edge 128 --web-size 128 --stage plan
```

The plan records the selected snapshot, grid, input deck, and emission model.
The next two stages calculate the six fields in spatial pieces, assemble the VTK
index for ParaView, and average the fields onto the 128³ browser grid:

```sh
julia --startup-file=no --project=. -t auto paraview_export.jl \
  --out "$STILL_EXPORT" --stage pieces
julia --startup-file=no --project=. paraview_export.jl \
  --out "$STILL_EXPORT" --stage finalize
```

Render the images and package the browser viewer:

```sh
pvbatch render_steady_state.py --export "$STILL_EXPORT" \
  --out results/visualization-2048 --products still
```

The output directory contains `four_fields.png`, `heating_comparison.png`,
`ohmic_heating.png`, `viscous_heating.png`, `interactive/`, and `interactive.zip`.
The viewer can also be packaged directly from a completed export, without
rendering the PNGs:

```sh
python3 visualization/package_web.py --export "$STILL_EXPORT" \
  --out results/visualization-2048
```

To inspect the new viewer, serve its output directory with `python3 -m http.server`
as above. For MPI rendering, launch `pvbatch` with the machine's MPI launcher and
omit `--symmetric`.

## Render a movie from the same snapshots

The shared movie uses the 51 `out2` snapshots from `1024_eta8e-4.out2.00000.athdf`
through `1024_eta8e-4.out2.00050.athdf`. The sequence exporter selects all `out2`
snapshots in the run directory and sorts them by their saved HDF5 time. The example
below uses the bundled continuous-rotation renderer with this snapshot set.

```sh
MOVIE_EXPORT=results/volume-1024-sequence
julia --startup-file=no --project=. visualization/export_sequence.jl 1024_eta8e-4 \
  --stream out2 --no-web --out "$MOVIE_EXPORT" --stage plan
julia --startup-file=no --project=. -t auto visualization/export_sequence.jl \
  --out "$MOVIE_EXPORT" --stage pieces
julia --startup-file=no --project=. visualization/export_sequence.jl \
  --out "$MOVIE_EXPORT" --stage finalize
```

`--no-web` skips the browser-grid calculation for the movie. Render and encode
900 frames at 30 frames/s for a 30-second movie:

```sh
pvbatch render_steady_state.py --export "$MOVIE_EXPORT" \
  --out results/visualization-1024-movie --products movie \
  --video-resolution 2880x2160 --frames 900 --fps 30 --ffmpeg ffmpeg
```

This writes `evolution.mp4`. Passing a single-snapshot export instead produces
`turntable.mp4`. This example rotates the volume throughout the sequence and cycles through density,
temperature, plasma beta, and Hα. Transitions between saved states blend rendered
images; the field values themselves are not interpolated in time.

Both exporters reuse completed pieces after checking their input and source
identities. Use a fresh output directory after changing the data or emission
settings. The renderer similarly reuses its completed frames when the rendering
settings match.

## Check and share the output

The verifier checks PNG dimensions, viewer checksums, and the complete MP4 decode:

```sh
python3 visualization/verify_volume_products.py \
  --out results/visualization-2048 --expect-grid 2048 --ffmpeg ffmpeg
python3 visualization/verify_volume_products.py \
  --out results/visualization-1024-movie --expect-grid 1024 --ffmpeg ffmpeg
```

Share the PNGs and MP4 directly. Upload `interactive/` to a static web host such
as GitHub Pages, or distribute `interactive.zip` with the local-server command.
The files `render.json`, `movie_timeline.json`, and the viewer's `manifest.json`
record the rendering settings, source snapshots, and field definitions.

## Interpreting the fields

Density is total particle number density. Ohmic and viscous heating are the saved
in-situ rates converted to erg cm⁻³ s⁻¹ and displayed on the same scale. Hα is the
intrinsic volume emissivity from the `schure_fi` prescription; its coefficients
are held at their 10⁴ K values below that temperature. The images show intrinsic
emission before extinction, radiative transfer, or instrumental effects.

The native rendering samples the simulation cells. The browser viewer displays
volume averages of the linear fields on the selected display grid, then applies the logarithmic
color scale. Opacity controls how much of the volume is visible; it does not
measure a physical filament width.
