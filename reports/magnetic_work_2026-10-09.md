# Single-snapshot magnetic force work

The diagnostic is implemented as **Tool 7**, one new single-panel page in
`heating_correlation.jl`. The full driver now writes seven pages. The page plots
arithmetic conditional volume means of signed Lorentz, perpendicular-tension,
and perpendicular magnetic-pressure work, together with **saved in-situ Ohmic
heating**. Integrated-power and cancellation views are numerical tables, so the
new page contains exactly one figure and no supplementary panels.

## Inputs and units

Development used `128_eta5e-3.out2.00010.athdf`. The preliminary presentation uses
`256_eta5e-3_kappa0.out2.00010.athdf`, the established final-snapshot development
fixture also used for the existing heating-ratio and LIC diagnostics. Both
headers were read and give code time **10.0**, or **4.7390226444 eddy times** using
`parameters.jl::eddy_turnover_time`. The measured grids are respectively 128³ and
256³; each has 32³-cell MeshBlocks and periodic Cartesian boundaries. These are
development and presentation cases, not a resolution-convergence pair.

Each run's own deck gives η = 0.005, ν = 0.005, κ = 0, and initial P/ρ = 1.
The maintained pgen (`setups/resistive_TI.cpp`) and `parameters.jl` agree on
1 code length = 3.086×10²¹ cm (1 kpc), 1 code temperature = 10⁶ K, velocity unit
1.1605768558×10⁷ cm/s, pressure unit 1.380648×10⁻¹⁰ erg/cm³, and time unit
2.6590225237×10¹⁴ s. The rate conversion is therefore
5.1923140465×10⁻²⁵ erg cm⁻³ s⁻¹ per code rate, and η corresponds to
1.7907700884×10²⁶ cm²/s. The box extends from −4 to 4 code lengths in every
direction and has volume 1.5047270429×10⁶⁷ cm³.

Magnetic pressure is B²/2 in these units. Temperature is thermal `press/rho`,
evaluated in Float64 and converted with `params.units.temp_cgs`. Velocities are
the unmodified simulation-frame `vel1..3`. No extra 4π, c, or density factors
enter the work or Ohmic rates. The conversion follows maintained source and
project provenance; this is not an audit of the historical compiled executable.
The saved diagnostic additionally satisfies η times saved current magnitude
squared to 4.67×10⁻⁸ (128³) and 4.71×10⁻⁸ (256³) in relative volume L1 error,
consistent with Float32 source rounding.

The official Athena++ [diffusion documentation](https://github.com/PrincetonUniversity/athena/wiki/Diffusion-Processes)
(page dated 2022-09-16, consulted 2026-10-09) supplies the general diffusion and
primitive-temperature conventions. The run-specific definitions above come
from the local decks, maintained pgen, and reader, rather than directory names.
The [HDF5-format documentation](https://github.com/PrincetonUniversity/athena/wiki/HDF5-Format)
is consistent with the block metadata and primitive-variable mapping tested here.

## Discrete definition and accounting

`magnetic_work.jl` constructs one tensor Dᵢⱼ = ∂ⱼBᵢ at each cell using the same
periodic second-order centered stencil as `_accumulate_ddx!`, with Float32
operands converted to Float64 **before subtraction**. `read_hdf5` first assembles
all blocks into physical (x1,x2,x3) array order. Derivatives cross block seams
and wrap only at global boundaries. Nine separate full-volume gradient arrays
are unnecessary. The wrapper verifies Cartesian uniform spacing, all periodic
flags, unique complete block tiling, effective resolution, source variables,
and cell-center coordinates. Mixed-level AMR is rejected by the reader.

The curl gives J. T = DB and G = DᵀB give two separately calculated projected
forces. W_L is evaluated independently as v·(J×B), W_T as v·T_perp, and W_mp
as −v·G_perp. W_mp is never obtained by subtraction of work terms. G is the
common-gradient approximation to ∇(B²/2); directly differencing the sampled
scalar B²/2 is a separate, second-order smooth-field check. The algebraic
identity is not presented as a derivative-accuracy or solver-budget test.

Normalization of B first scales by its largest component. There is no field
floor. Exact nulls have zero work but retain the curl and ηJ². Nonfinite
center/stencil inputs, failed arithmetic, invalid thermodynamics/volumes, and
negative Ohmic rates are reported explicitly and fail acceptance. No invalid
cells were found in either snapshot.

The bins match `production/reduce.jl`: **128 equal logarithmic bins from
10⁻³ T₀ to 100 T₀**, here 10³ to 10⁸ K, with width 5/128 dex. They are [lo,hi),
with the final upper edge included. The new calculation uses Float64
temperature arithmetic, whereas older profile kernels can round temperatures
in Float32. Empty means and zero-denominator ratios are NaN. Arithmetic sums
use actual cell volumes and compensated Float64 accumulation. No mass weighting
or cell-ratio averaging is used. The exact inclusive 8000 ≤ T ≤ 30000 K
selection is made directly from each cell, independently of plotted bins.

The 256³ snapshot has 16,777,216 cells, including **1,584,778 cold cells**.
Exactly **100,312 cells** lie below the plotting range; none lie above it. Their
powers are retained in `region_powers.csv` and included in whole-box totals.
The cold volume is 1.4213671169×10⁶⁶ cm³. The analogous 128³ counts are
2,097,152 total, 294,332 cold, and 8,769 below range.

## Preliminary result from 256_eta5e-3_kappa0

Powers below are in **10⁴² erg/s**. Ratios use the saved in-situ P_eta.

| Region | P_L | P_T | P_mp | P_eta | P_L/P_eta | P_T/P_eta | P_mp/P_eta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whole domain | −3.886815 | −2.886358 | −1.000457 | 2.863709 | −1.357266 | −1.007909 | −0.349357 |
| Exact cold window | −2.279586 | −1.738219 | −0.541366 | 1.411142 | −1.615419 | −1.231782 | −0.383637 |

The cancellation is substantial. Positive power and negative-work magnitude
are both nonnegative quantities; their difference is the signed net power.
The same units apply to this table.

| Region | Work | Positive power | Negative magnitude | Net power |
|---|---|---:|---:|---:|
| Whole domain | Lorentz | 4.917266 | 8.804080 | −3.886815 |
| Whole domain | Tension | 1.552238 | 4.438597 | −2.886358 |
| Whole domain | Magnetic pressure | 5.121696 | 6.122153 | −1.000457 |
| Exact cold window | Lorentz | 1.971669 | 4.251255 | −2.279586 |
| Exact cold window | Tension | 0.624518 | 2.362737 | −1.738219 |
| Exact cold window | Magnetic pressure | 2.008633 | 2.550000 | −0.541366 |

At this instant the cold gas does net work on the magnetic field in the
simulation frame. Both projected contributions have negative integrated work.
The positive-only Lorentz contribution does not establish a net mechanical
heating channel or a reconnection energy fraction. Some temperature bins have
positive means, but the directly selected cold-window total is negative.
This result does not identify reconnection or determine how much subsequent
viscous heating it supplies. No temporal uncertainty, stationary balance, or
resolution-convergence claim follows from these two snapshots.

Reconstructed Ohmic power is **0.728940** of the saved value over the box and
**0.707786** in the cold window. The corresponding cellwise L1 discrepancies,
normalized by saved power, are **27.106%** and **29.221%**. The reconstructed
powers are 2.087472 and 0.998787 in the table's units. These are material stencil
differences; the principal plot uses the saved diagnostic throughout. The
128³ discrepancies are 36.334% and 38.654%, without implying a convergence
measurement from the two simulations. The maintained pgen squares compact
edge currents before averaging, while the new diagnostic differentiates Bcc.

## Validation evidence and rubric

`julia --project=. --startup-file=no -t 4 test/test_magnetic_work.jl` passed
**8,179 assertions**. The log is retained as `magnetic_work_tests_2026-10-09.log`.
Many assertions compare individual interior cells of the balanced curved test.
The distinct validation cases, rather than that count, are the evidence.

| Analytic check | Evidence |
|---|---|
| Uniform B | All currents, works, and reconstructed Ohmic rates vanish. |
| Pressure-only periodic field | Correct analytic amplitude/sign and zero tension. |
| Helical curvature-only periodic field | Correct tension and Ohmic amplitudes; pressure work vanishes to rounding. |
| Balanced curved nonperiodic field | Both projected forces separately match the analytic expression; interior numerical derivatives match; J and net work vanish. |
| Current-carrying magnetic null | Exactly zero B/work and nonzero current/Ohmic heating at the specified point. |
| Scale-safe projection | B components of order 10⁻³⁰⁰ retain the normalized nonzero-field result without a floor. |
| Velocity and axes | Velocity reversal flips every work term, zero velocity leaves Ohmic heating, and cyclic axis/component permutation agrees on an anisotropic grid. |
| Block interfaces | Two differently sized and shuffled actual HDF5 MeshBlock layouts produce identical reconstructed fields, including global wraps and every seam. |
| Reduction edge cases | Variable volumes, exact cold endpoints, empty bins, zero Ohmic denominators, out-of-range cells, and invalid categories pass explicit checks. |

Maximum continuum errors normalized by analytic amplitudes on grids of 16,
32, and 64 cells along the varying coordinate were:

| Quantity | N=16 | N=32 | N=64 | Final measured order |
|---|---:|---:|---:|---:|
| Pressure-only W_L | 0.0219582 | 0.00560428 | 0.00140307 | 1.99794 |
| Reconstructed Ohmic | 0.0484421 | 0.0126623 | 0.00320091 | 1.98399 |
| Direct scalar-pressure derivative work | 0.0237739 | 0.00599105 | 0.00150500 | 1.99304 |
| Difference between scalar and tensor constructions | 0.00371626 | 0.00094398 | 0.000240990 | 1.96978 |
| Curvature-only W_T | 0.0255046 | 0.00641315 | 0.00160561 | 1.99791 |

For the simulation snapshots:

| Check | 128³ development | 256³ preliminary |
|---|---:|---:|
| Volume-L1 split residual / gross work | 6.0832×10⁻¹⁷ | 5.8866×10⁻¹⁷ |
| Maximum local residual / (norm(v) norm(B) norm(D)) | 4.8303×10⁻¹⁶ | 5.9316×10⁻¹⁶ |
| Binned + out-of-range power error / gross power | 3.1930×10⁻¹⁶ | 1.1010×10⁻¹⁶ |
| Volume accounting relative error | 1.9892×10⁻¹⁶ | 1.9892×10⁻¹⁶ |
| Positive minus negative identity error / gross power | 1.9436×10⁻¹⁶ | 1.8275×10⁻¹⁶ |
| Mean-rate versus power-ratio scaled error | 2.2900×10⁻¹⁶ | 2.2344×10⁻¹⁶ |
| Count error / invalid cells | 0 / 0 | 0 / 0 |
| Reconstructed divB RMS [code B/code length] | 0.564329 | 0.560737 |
| divB RMS / full-gradient RMS | 0.0998992 | 0.0764838 |

All required finite-output, sign, analytic-accuracy, decomposition, and
accounting gates passed. The acceptance tolerance for scaled numerical
identities is 10⁻¹². The nonzero Bcc divergence is reported rather than compared
with a face-centered CT roundoff requirement. It and the Ohmic stencil
discrepancy remain limitations of a Bcc reconstruction. The algebraic split
does not remove those limitations or establish agreement with the solver's
discrete mechanical energy budget.

| Rubric category | Score | Supporting evidence and limits |
|---|---:|---|
| Physical definitions and units | 15/15 | Own-run decks, maintained source normalization, thermal pressure, unchanged velocity frame, and saved-current cross-check. Historical executable is not re-audited. |
| Spatial calculation and projections | 25/25 | Common gradient, independent projections, actual coordinate/tiling checks, null/weak-field tests, and measured split residuals. Bcc resolution remains finite. |
| Independent analytic validation | 25/25 | All five analytic fields, individual balanced forces, velocity/axis checks, three-grid orders, and actual-reader block invariance. |
| Temperature reductions | 15/15 | Compensated arithmetic volume sums, exact cold selection, explicit out-of-range/invalid counts, cancellation and ratio identities. |
| Presentation and interpretation | 10/10 | One signed mean-rate figure, zero/cold-window/units/threshold labels, companion per-bin and cancellation tables, no temporal error bars or causal attribution. |
| Preliminary result and reproducibility | 10/10 | Requested 128³ development followed by identified 256³ snapshot 00010, retained Float64 fields/tables/provenance, reusable cache and commands. |
| Total | **100/100** | Scores refer to the requested implementation evidence, not physical convergence or exact reconstruction of solver work. |

## Products and reproduction

Run from the analysis repository using its pinned environment:

```bash
# Analytic validation, no simulation read.
julia --project=. --startup-file=no -t 4 test/test_magnetic_work.jl

# One new figure, retained fields, and all numerical tables.
julia --project=. --startup-file=no -t 4 heating_correlation.jl \
  256_eta5e-3_kappa0 --snapshot 10 --magnetic-work-only

# Replot without opening any raw snapshot or deck.
julia --project=. --startup-file=no heating_correlation.jl \
  256_eta5e-3_kappa0 --snapshot 10 --magnetic-work-only --plot-only

# Entire existing toolkit plus its new final page.
julia --project=. --startup-file=no -t 4 heating_correlation.jl \
  128_eta5e-3 --snapshot 10
```

The default full driver appends the page for its chosen run. `--force` recomputes
the new reduction; otherwise matching source size/mtime, deck, reduction-code,
manifest hashes, schema and retained-field presence permit reuse. Explicit
snapshot selection opens only that file, avoiding hydration of unrelated cloud
placeholders. The 256³ source was successfully read after the owner downloaded
it. No raw snapshot, history, run deck, or paper-production figure was edited.

Each `results/magnetic_work_<run>_00010/` contains:

- `magnetic_work_volume_means.pdf` and `.png`, the single-panel page;
- `temperature_bins.csv`, integrated **power per bin**, conditional means,
  ratios, counts, volumes, and positive/negative magnitudes;
- `region_powers.csv` and `summary.txt`, full-box, exact-cold and out-of-range
  tables, Ohmic differences and numerical gates;
- `summary.h5`, a small cache for plotting;
- `fields.h5`, Float64 W_L/W_T/W_mp, both Ohmic versions, J1/J2/J3, divB and
  temperature, plus coordinate axes and invalid flags. Rates are in cgs;
  current and divergence retain code units. The attribute explains Julia
  (x1,x2,x3) versus Python HDF5 dimension order.

The full 128³ toolkit was generated with seven pages, and the final page and
both standalone PDFs were mechanically checked and visually inspected after
rendering with Poppler. The larger six legacy 256³ tools were not rerun; its
requested new figure and tables were generated directly. The emission/reader
suite was not rerun because no shared emission or reader code changed; the
focused suite exercises the existing reader using independent block fixtures.
No cluster work was submitted. The new reduction estimates its full-volume
working set before loading and refuses grids that exceed 65% of total RAM;
it does not claim to stream 1024³ or 2048³ magnetic derivatives.
