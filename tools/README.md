# Optional emissivity table regeneration

The analysis uses the tables already supplied in `setups/emissivity_tables/`.
Regeneration is optional and changes provenance timestamps and hashes. Keep the
original tables when reproducing the retained products.

The recorded table headers identify Python 3.12.2, PyAtomDB 1.2.1, NumPy 2.5.2,
and AtomDB data 3.0.9. The Python generator uses `tomllib` on Python ≥3.11.
Set up a separate environment if regeneration is needed:

```sh
python3 -m venv tools/.venv-atomdb
tools/.venv-atomdb/bin/python -m pip install pyatomdb==1.2.1 numpy==2.5.2
export ATOMDB=/absolute/path/to/a/dedicated/atomdb-3.0.9
tools/.venv-atomdb/bin/python tools/setup_atomdb.py
julia --startup-file=no --project=. tools/make_emissivity_tables.jl
```

The setup script downloads AtomDB CIE data. It replaces a different installed
version at the selected location, so use a dedicated directory. It does not
download the non-equilibrium tables. The Julia wrapper derives the low-temperature
ionization fraction from `schure_curve.jl` and passes the composition normalization
to Python; do not substitute a manually chosen fraction.

The fiducial `schure_fi` table, the ionized-floor sensitivity table, and the APEC
cross-check have different roles. Runtime coefficients clamp below 10000 K.
Scientific table headers, including original config hashes, are unchanged.
The runtime can warn that the configuration hash differs from the table-generation
hash; that warning already occurred with the working configuration and can also
reflect comment edits. Compare the actual `[tables]`, `[xray]`, and `[halpha]`
settings before deciding whether regeneration is needed.
