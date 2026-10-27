# Emissivity tables

The volume exporter uses the tables in `setups/emissivity_tables/` to calculate
Hα emission from the simulated density and temperature. We include the generated
tables so that the visualization can be reproduced without installing AtomDB.
The same emission module also provides coefficients for the X-ray
band from 0.5 to 2.0 keV.

`emission_config.toml` selects the tables and prescription. Our Hα visualization
uses `schure_fi`. The `ionized` table provides a fully ionized sensitivity case,
and the APEC Hα table is a cross-check. The volume-export entry point requires
`schure_fi` to reproduce the shared visualizations.

## Regenerate the tables

Run these commands from the repository root. The supplied tables record
Python 3.12.2, PyAtomDB 1.2.1, NumPy 2.5.2, and AtomDB data 3.0.9. Create a separate
Python environment and choose a dedicated directory for the atomic data:

```sh
python3.12 -m venv tools/.venv-atomdb
tools/.venv-atomdb/bin/python -m pip install pyatomdb==1.2.1 numpy==2.5.2
export ATOMDB=/absolute/path/to/atomdb-3.0.9
tools/.venv-atomdb/bin/python tools/setup_atomdb.py
julia --startup-file=no --project=. tools/make_emissivity_tables.jl
```

`setup_atomdb.py` downloads the AtomDB 3.0.9 collisional
ionization equilibrium data to `$ATOMDB`. Choose a dedicated directory because
the setup script replaces a different AtomDB version at that location.

The Julia driver derives the cold-branch ionization fraction from the two Schure
source tables through `schure_curve.jl`. It then passes that fraction and the
composition constants from `parameters.jl` to the Python generator. The generated
coefficients include the ionization correction in the table value, so the runtime
emissivity uses the same fixed-composition `n_e n_H` normalization as the cooling
calculation.

Generation writes the four tables in `setups/emissivity_tables/`. Their headers
record the input configuration, atomic-data versions, and normalization. Runtime
interpolation uses logarithmic temperature and holds coefficients at their
10⁴ K values below that temperature. Keep the supplied tables for reproducing
the shared visualization; regenerate them when deliberately changing the
emission model.
