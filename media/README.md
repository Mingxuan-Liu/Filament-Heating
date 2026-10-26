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

## Rebuilding the presentation products

The Julia exporter uses the same `RECON_DATA_ROOT` and run-directory resolution
as the analysis scripts. It needs the raw snapshot, its input deck, and the
emissivity tables. A metadata-only plan for the latest eligible snapshot is:

```sh
julia --startup-file=no --project=. paraview_export.jl 2048_eta3e-4 \
  --stream out2 --out results/volume-2048 --stage plan
```

Use an explicit `--snapshot /path/to/2048_eta3e-4.out2.00056.athdf` to pin the
included viewer's state. The `pieces` and `finalize` stages produce native VTK
pieces and browser data. `visualization/export_sequence.jl` instead pins a
chronological sequence for a movie. Raw-data processing requires suitable memory
and storage; one 1024³ export has 24 GiB of native field arrays before overlap.
Use a fresh export directory with this source copy because existing export plans
validate source hashes.

Run `render_steady_state.py` with ParaView's `pvbatch`, using `--export DIR` and
`--products still` or `--products movie`. The renderer requires NumPy, Pillow,
and Matplotlib in ParaView's Python; movie encoding requires ffmpeg with libx264.
MPI rendering must not use `--symmetric`. `visualization/package_web.py` packages
the completed browser arrays, and `visualization/verify_volume_products.py`
checks complete renderer output directories. The `scripts/volume_ffmpeg.sh`
helper uses the pinned Julia FFmpeg library through `volume_julia.sh`; it expects
the original `WORK`/`JULIA_ROOT` environment. An installed ffmpeg executable can
be passed to the renderer directly with `--ffmpeg`.

## Sharing through GitHub

A GitHub README can show the PNG and link to the movie. GitHub supports uploaded
video attachments, with a 10 MB limit for free-plan videos and 100 MB for paid
plans. A relative MP4 link in a README should be treated as a download link,
rather than a guaranteed inline player. [Attachment documentation](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files)

The interactive viewer cannot execute inside a README because GitHub filters
scripts and iframes. Host the unchanged viewer directory on GitHub Pages and
link to it, or distribute its ZIP and use the local-server command above.
[Markdown restrictions](https://github.github.com/gfm/#disallowed-raw-html-extension-)
and [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)

For a release, attach the MP4 and the prepared `dist/interactive.zip` as download
assets. Releases accept individual assets below 2 GiB. The ZIP is kept outside
tracked source to avoid duplicating the viewer payload. No release or website
has been published by this preparation. [Release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

The 58.35 MiB movie fits GitHub's 100 MiB Git file limit but exceeds its 50 MiB
warning threshold and 25 MiB browser-upload limit. GitHub Pages permits a 1 GB
site with a soft 100 GB/month bandwidth limit. These limits were checked on
2026-10-26. [File limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
and [Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)
