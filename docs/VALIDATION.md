# Extraction and validation

Checked locally on 2026-10-26 with Julia 1.12.0 and the pinned manifest. This
records software and artifact checks, not a new simulation or cluster benchmark.

## Scope and changes

The extraction follows the complete 21-page October 25 manuscript, including
all 12 figures and reported numerical quantities. The private source revision is
`d7c1a3340934ff8ec5a7f50f3281b68f1a84109a`. Source files keep their relative paths.
The original analysis scripts and raw data were not edited.

Comments and docstrings were shortened after inspecting the retained scripts.
Physics definitions, units, estimator contracts, memory safeguards, saved-field
provenance, cache checks, shebangs, and scheduler directives were retained. The
core and production passes alone removed 3,389 lines of documentation/commentary.
Copied Julia executable syntax and Python ASTs agree with their originals after
excluding documentation and line metadata. Parsed Project, Manifest, and emission
configuration values are unchanged. This comparison does not equate documentation
hashes with the historical source-byte hashes stored in caches.

The explicit functional additions/changes are:

- `scripts/apj_figures.sbatch` uses `TG-PHY260428`, matching the owner's current
  paper-analysis instruction. The copied old directive had a stale allocation.
- `scripts/render_paper_energetics.jl` verifies and renders only the exact Figure 11
  archive, whose original code hash is preserved. The general reduction/cache
  validation remains unchanged.
- `test/runtests.jl` selects the tests for this reduced source distribution.
  A checksum-corruption test covers the fixed archive reader.

## Results

| Check | Result |
|---|---|
| Focused Julia tests | 3,851 assertions passed across seven scripts; 78.62 s wall time |
| Python batch mocks | 15 passed; 1.99 s |
| Python copied-source comparison | Ten files have matching executable ASTs after docstring removal |
| Shell syntax | All included shell/batch entry points passed `bash -n` |
| Ordinary cached paper rendering | Nine selected manuscript PDFs rendered; all mechanical geometry/font/style checks passed |
| Figure 11 archived rendering | Verified original checksum, run, snapshot, time, schema, source identity and recorded history validation; rendered successfully |
| Saved-paper comparison | All ten generated PDFs rasterized at 110 dpi are pixel-identical to the corresponding saved paper PDFs |
| Visual figure inspection | All ten rerendered products inspected in a contact sheet; no new layout defects observed |
| Movie | Original SHA256 preserved; H.264 metadata verified and all 900 frames decoded successfully |
| Viewer | All recorded asset hashes preserved; ZIP CRC check passed; Chrome loaded the viewer and visibly rendered Hα with the correct 2048³ source/128³ display labels |
| Viewer controls | Hα/viscous/Ohmic selection states, legend updates, and empty-selection prompt worked. Later screenshot capture became unreliable after an external window change; every switched field/cutaway was not visually reverified |

The synthetic tests include uniformly refined-grid midplane routing, cache
preservation, clipping diagnostics, additive temperature energetics, threaded
worker equivalence, chronological latest-state selection, and rejection of a
modified archived cache. Test and rendering outputs are isolated under the ignored
`results/validation/` directory or temporary fixture directories. The paper output
directory was not overwritten.

## Not performed or unavailable

- No new raw-volume production reduction, remote job submission, or live scheduler
  query was performed. No source publication, GitHub upload, or hosting activation
  occurred.
- Figure 2's effective-2048 slice inputs and eight of Figure 4's nine spectrum
  caches were unavailable locally. Their source routes remain included; neither
  figure is represented as a successful complete local rerender.
- The separate data-dependent physical-normalization checks and the omitted
  exploratory emission test suite were not run. No new atomic tables were generated.
- The large diagnostic `diagnosis.jl` and full spectral comparison were not rerun
  against production volumes. Their copied executable syntax is unchanged.
- This task did not revise manuscript prose, audit its external literature, or
  reconstruct the historical simulation executable.

The prepared checkout retains full logs and the figure pixel-comparison results
under `results/validation/`. They are excluded from the public source tree.
`source_manifest.json` records copied source/artifact identities independently of
those local logs. Raw simulation data and the full production cache set remain
available by author request, not as files supplied by this repository.
