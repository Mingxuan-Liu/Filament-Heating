# Numerical sources for the manuscript

This map covers the October 25, 2026 draft titled *Current Sheets and Dissipative
Heating of Cold Gas in Multiphase Plasmas*. It identifies reproducible project
measurements, prescribed inputs, and algebraic estimates. It is not a new
literature review or an independent validation of the simulation executable.

## Inputs and measurement conventions

| Quantities in the paper | Source and estimator |
|---|---|
| Domain, composition, reference units, transport coefficients, forcing, heating taper | Each run's own `athinput` and cooling table, read by `file_reader.jl` and `parameters.jl`. The vendored problem generator is reference provenance only. |
| Applied heating, 63% of initial cooling; cooling time and equilibrium temperatures | `HEATING_APPLIED_FACTOR` in `parameters.jl`; `production/cooling_equilibria.jl`, own-run cooling table, and cached parameters. The saved net-cooling history already contains applied heating. |
| Cold/hot temperature peaks, density, Mach number, plasma beta, Alfvén speed | `1024_eta8e-4/snap00050.h5`, `profiles/volume/*` and `profiles/mass/*`; `production/profiles.jl`. The Alfvén statistic is an RMS, while density, beta, and Mach number use conditional arithmetic means. |
| Magnetic/thermal pressure and field amplification at the peaks | Matching volume density and mass-weighted RMS Alfvén profiles. In normalized units, `Pmag/P0 = (gamma/2)*(rhoV/rho0)*(vA_rms_M/cs0)^2`. Thermal pressure uses density and temperature-bin bounds. Do not infer these averages by inverting mean beta. |
| Representative gas RMS speeds and signed compressive/expansive work | `diagnosis.jl` with `field_deriver.jl`. These quantities are not retained in the standard production caches. Pressure work is `-P div(v)` and uses signed linear accumulation, with ratio-of-means for its cooling normalization. Recalculation needs raw fields and suitable memory. |
| Time-averaged heating budgets, cold shares, viscosity share, convergence points | Frozen measured `CONVERGENCE_RUNS` in `production/runs.jl`; remeasurement via `compare_spectrum.jl --history-only` and `production/tools/conv_point.jl`. Ratios of averaged powers are distinct from mean per-cell ratios. |
| Numerical diffusivity thresholds and the resolution extrapolation | `compare_spectrum.jl` and `production/dissipation_convergence.jl`. Thresholds at 128³ and 256³ were read from spectral departures. The 4/3 exponent is prescribed, not fitted by the renderer. The off-anchor effective-2048 point is excluded from the numerical-diffusivity plot. |
| Mean local heating/cooling, its logarithmic scatter, and the integrated power ratio | Final `profiles/{volume,mass}/{ohm,visc,cool,frac_*}`. A mean of cell ratios is not `(mean Ohmic + mean viscous)/mean cooling`. The phase plots in Appendix D use globally normalized occupancy and overlaid full-bin means. |
| Appendix A net thermal source | Nine 512³ `run.h5` histories; `production/survey_history.jl`. `Edot_cool` is a signed volume integral including prescribed heating, not pure radiative luminosity. |
| Appendix B weighting comparisons | Ratios of matching mass/volume profiles in the same final snapshot. The displayed mass-weighted rates still have volumetric units; they are not power per unit mass. |
| Appendix C exact phase fractions, power per temperature dex, power/cooling and power/mass | The included `reference/temperature_energetics/00050.h5`; `production/temperature_energetics_core.jl`, `temperature_energetics_parallel.jl`, and `temperature_energetics_reduce.jl`. `scripts/render_paper_energetics.jl` writes a detailed numerical report from this fixed archive. |
| Qualitative Hα/soft-X-ray interface ordering | `scripts/export_emissivity_slice.jl` and `scripts/plot_emissivity_slice.py`, with the `512_eta2e-3` snapshot 00010. The close-up is selected using temperature geometry, not emissivity peak ordering. This is one illustrative slice, not a measured converged sheath thickness. |
| Sheet Lundquist-number/resolution estimates | Algebra using the cold-bin Alfvén speed, assumed sheet length `0.1L`, threshold `S=10^4`, and the numerical-diffusivity guide. These are extrapolations with stated assumptions, not a new simulation. |
| Appendix E Hα power/yield requirement | Analytic equations and atomic assumptions in the manuscript; not an output of a simulation reduction. The condensation-flux proxy in older exploratory work is not used. |

Fresh-run history averages start at elapsed time ≥2 eddy times. Restart rows use
the last two thirds of their recorded histories. Errors in the convergence plots
are ±3σ temporal scatter. Preserve the per-run windows when remeasuring rows.
`conv_point.jl` prints rows for review; it never changes the frozen table itself.

For the final fiducial cold peak, the conditional-bin center is approximately
10843 K. The mean local total heating/cooling ratio is about 1.47, while the
ratio of bin-integrated powers is about 0.824. They answer different questions.
The exact inclusive 8000–30000 K window in the archived instantaneous state has
volume fraction 0.08709032647, mass fraction 0.4798993021, and fraction of total
explicit power 0.6785037970. Its heating per unit mass is 1.413846184 times the
whole-box value. These are single-snapshot measurements, not the time-averaged
convergence values. The archive preserves full precision and validation records.

## Supporting commands

Run from the repository root after configuring data/caches. The first two can
read substantial data; inspect their run selection before execution.

```sh
julia --startup-file=no --project=. -t auto diagnosis.jl 1024_eta8e-4
julia --startup-file=no --project=. compare_spectrum.jl --history-only --mode=eta \
  1024_eta1.6e-4 1024_eta3e-4 1024_eta8e-4
julia --startup-file=no --project=. production/tools/conv_point.jl --production
julia --startup-file=no --project=. scripts/render_paper_energetics.jl
```

Joint-heating statistics remain because the production cache/plot pipeline
imports them. Their optional PDF is not a numbered manuscript figure. The
separate exact-cell ratio experiments are omitted. The manuscript's channel
fractions come from integrated budgets, not fitted log-log exponents or mean
per-cell channel ratios.

## Limits of the supplied artifacts

The Figure 11 cache is an actual fiducial 1024³ product from job 3611288. Older
development reports referring to 128³ or 256³ calculations do not describe it.
The archive's original checksums and recorded remote paths are retained.
Reference reports hashed by the reducer document methods; they do not prove the
identity of the historical production executable.

The source distribution omits raw snapshots, histories, decks for the production
suite, and the complete cache collection. Figure 2 and the full Figure 4 survey
could not be rerendered from the locally available inputs during extraction.
The accompanying movie and viewer are presentation artifacts; their coarse
display data cannot replace native fields in quantitative analyses.
