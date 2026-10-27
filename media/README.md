# Movies and volume viewer

The files here are retained presentation products. They can be viewed without
Julia, ParaView, or the simulation snapshots.

| Product | Source | Display |
|---|---|---|
| [Evolution movie](1024_eta8e-4/evolution.mp4) | `1024_eta8e-4`, saved states through `out2.00050` | Native 1024³ volume rendering; H.264, 2880 × 2160, 30 seconds, 30 fps; 58.35 MiB |
| [Four-field image](2048_eta3e-4/four_fields.png) | `2048_eta3e-4`, `out2.00056` | Native 2048³ volume rendering |
| [Interactive viewer files](2048_eta3e-4/interactive/) | `2048_eta3e-4`, `out2.00056`, code time 5.26000023 | 128³ display grid made from linear-field volume means of the 2048³ data; 48.06 MiB |

Open the MP4 in a video player. To use the viewer, serve `media/` over HTTP from
the repository root:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory media
```

Open <http://127.0.0.1:8000/2048_eta3e-4/interactive/> in a browser with WebGL2.
The viewer provides field selection, opacity, rotation, zoom, and a spatial
cutaway. Opening `index.html` directly with `file://` does not supply the HTTP
origin needed to fetch the data arrays. No external JavaScript libraries,
analytics, or server computation are required.

## Interpretation and provenance

Density is total particle number density. Ohmic and viscous heating are saved
in-situ rates converted to erg cm⁻³ s⁻¹; they share a display scale. Hα is intrinsic
volume emissivity with the `schure_fi` prescription and coefficients clamped
below 10⁴ K. It includes no extinction, radiative transfer, or telescope response.
Opacity is a display setting. The coarse viewer cannot resolve structures below
its display-cell scale.

Movie transitions blend rendered images between saved states, without
interpolating physical fields. [The frame timeline](1024_eta8e-4/movie_timeline.json)
records the source states and blending weights. The movie checksum and render
settings accompany the MP4. The viewer's `manifest.json` records its native and
display grids, units, source snapshot, and field checksums; `build.json` adds
checksums for the viewer code. These retained files have not been regenerated
from the cleaned source copy. The PNG provenance describes the original
four-image rendering campaign; only its four-field PNG is included here.

## Rendering precomputed exports

The included media can be played or hosted as supplied. Raw Hα/X-ray calculation
and native-volume export are outside this distribution.

`render_steady_state.py` renders supplied precomputed VTK exports with ParaView's
`pvbatch`, using `--export DIR` and `--products still` or `--products movie`.
The native exports are not bundled; they are distinct from the coarse browser
arrays in this directory. The renderer requires NumPy, Pillow, and Matplotlib
in ParaView's Python; movie encoding requires ffmpeg with libx264. MPI rendering
must not use `--symmetric`.

`visualization/package_web.py` packages precomputed browser arrays and verifies
their checksums. `visualization/verify_volume_products.py` checks complete renderer
output directories. The `scripts/volume_ffmpeg.sh` helper uses the pinned Julia
FFmpeg library through `volume_julia.sh`; it expects the original `WORK`/`JULIA_ROOT`
environment. An installed ffmpeg executable can be passed to the renderer directly
with `--ffmpeg`.