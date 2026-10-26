# Uniform-heating normalization audit — 2026-09-22

Scope: read-only inspection of the maintained problem generator, the `1024_eta8e-4` run deck and cooling table, and the local Athena cooling implementation explicitly requested by the owner. The requested root `Setup/` does not exist; the source is under `Setups/WORK_RECONNECTION/athena/`. No simulation source, input deck, table, or raw output was changed, and no cluster work was performed.

## Result

The nominal deck value is **1.465374e-23 erg cm^-3 s^-1**. The local cooling implementation multiplies its effective energy contribution by approximately **1/(gamma mu^2) = 1.5746**, yielding **2.3074e-23 erg cm^-3 s^-1**, or approximately **63%** of the initial radiative cooling rate. The manuscript's rounded 2.31e-23 and 63% describe this applied normalization.

Given that the input is documented as a volumetric energy rate, the extra dimensionless multiplier is a normalization error in this implementation of the uniform-heating extension. It is not required by Townsend integration or the Schure table convention. Do not remove it retrospectively from the interpretation of existing runs, or change existing decks to match the manuscript number.

## Trace through the code

- `schure_curve.jl:223,497`: heat_frac=0.4 and nominal heating = heat_frac * cooling_rate_cgs(n0,Lambda_T0). The generated table header records heat_frac=0.40 and nominal hot equilibrium 3.5e7 K.
- `../Data/1024_eta8e-4/athinput.resistive_TI_1024:82`: dedt_heat_cgs=1.465374e-23; taper midpoint 0.5 T0 and width 0.01 T0 at lines 83–84.
- `setups/resistive_TI.cpp:700,1121–1123`: reads the input unchanged, multiplies by HeatingSwitch(T), then passes it to townsend_cooling_heating in cgs. Line 1135 converts returned temperature to code energy with rho/(gamma-1).
- `../Setups/WORK_RECONNECTION/athena/src/cooling/cooling.hpp:96`: divides cooling-table values by 1e-23.
- Same source, lines 425–435: C=1e-23*(gamma-1)*mu/(kB*mu_e*mu_H*m_u).
- Same source, lines 449–457: H=(m_u/mu)^2*mu_e*mu_H/(1e-23*gamma).
- Same source, lines 472,495,601,707: net dimensionless cooling = Lambda/1e-23 - H*Gamma_in/rho^2, evolved with the factor C*rho.

The local `athena-1-few_mode_pgen_OLD/src/cooling/cooling.hpp` is byte-identical to the inspected main header. The nested `athena_snclouds` headers do not contain this uniform-heating extension and are not evidence for this call path.

Inspected main cooling.hpp SHA-256:
`674b14265f0be69a79a4a4ce49288cf7a09c0ac90ab3af4a82a9308471059071`.

## Derivation

For common gamma and composition between the cooling routine and problem generator,

    u = rho*kB*T / [(gamma-1)*mu*m_u]
    dT/dt = -C*rho * [Lambda/1e-23 - H*Gamma_in*f(T)/rho^2]

therefore

    du/dt = -n_e*n_H*Lambda + Gamma_in*f(T)/(gamma*mu^2).

To represent a physical input Gamma_in directly, the net-table conversion would instead require

    H_required = m_u^2*mu_e*mu_H/1e-23,

without the extra 1/(gamma*mu^2). This is an algebraic comparison only; no solver correction was made.

There is a very small composition-rounding difference: the solver evaluates mu_c=1/1.62=0.617283950617, while the maintained pgen uses mu_p=0.6173. Retaining this difference gives applied heating factor 1/(gamma*mu_c*mu_p)=1.574599060424, instead of 1.57464 for identical mu. The analysis constant using mu_p twice is 1.574558121913; the discrepancy is 0.0026% and does not affect either quoted manuscript number. The cooling rate in the pgen energy units has a corresponding mu_c/mu_p factor.

## Numerical verification

Compiled a small standalone C++ harness that includes the actual local cooling.hpp unchanged, calls its public townsend_cooling_heating routine, and converts its temperature change to volumetric energy using the maintained pgen constants. No Athena simulation or large data reduction was run.

1. Negligible, constant radiative cooling isolates uniform heating. Tested n=0.02, 1, and 10 cm^-3 with taper factors 1 and 0.5. All six cases agree with the derived heating rate to relative error below 8e-15. Full heating gives 2.30737652357e-23; half heating gives 1.15368826179e-23 erg cm^-3 s^-1. The result is independent of density as expected for a volumetric source.
2. Using the actual run cooling table at its nearby temperature knot T=992459.3 K, compare temperature updates with and without nominal heating. The inferred difference tends toward the same factor as the test step is reduced:

| dt [s] | inferred heating [erg cm^-3 s^-1] | ratio to input |
|---:|---:|---:|
| 1e7 | 2.30737745047e-23 | 1.57459969296 |
| 1e8 | 2.30738579340e-23 | 1.57460538634 |
| 1e9 | 2.30746923279e-23 | 1.57466232701 |

A table knot avoids confusing interpolation of the net cooling function with the uniform-source normalization. Finite-step differences in a cooling-plus-heating experiment need not equal a constant heating rate exactly, since the two trajectories have different radiative losses.

The table's log-log interpolant gives Lambda(1e6 K)=1.61454352517e-22 and n_e*n_H*Lambda=3.66065901579e-23 in the analysis convention. The applied rate is 0.630317 of that value (0.630334 when also carrying the solver/pgen mu rounding through the cooling rate). The small difference from 0.4*1.5746=0.62986 comes from sampling/interpolating the written table rather than using the generator's exact anchor. All round to 63%.

The gamma-factor is not threefold application of the RK3 source: stage RHS durations are dt, dt/4, and 2dt/3 with corresponding state averaging; a constant source receives one full dt in aggregate (`time_integrator.cpp:576–602,1885–1903`).

## Scope of the conclusion

This independently verifies the local implementation and the recorded run parameters. It does not establish the source hash of the production executable on Stampede3; no binary/build provenance is present in the inspected local run directory. Existing project documentation records the same normalization from earlier budget checks. The isolated solver test is a direct verification of the source behavior, not a new measurement from production snapshots.
