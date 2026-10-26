# Figure 11 archive

These files are the transferred output for `1024_eta8e-4.out2.00050`, code time
5.0, effective grid 1024³. `latest_figure.toml` records job 3611288 and the
2026-10-18 production calculation. The three TSV files expose the primary,
doubled, and shifted temperature bins; the paper uses the primary bins from
this one snapshot. No temporal pooling is performed.

The HDF5 cache and provenance files are preserved byte for byte. Recorded source
paths describe the original calculation and need not exist on the reader's
machine. They are not new input locations.

```sh
julia --startup-file=no --project=. scripts/render_paper_energetics.jl
```

Run that command from the repository root. It verifies the exact archive SHA256,
run, snapshot, time, schema, original reducer identity, and recorded history
validation before rendering. It also writes a numerical report under `results/`.
It does not open raw snapshots or authorize reuse as a reduction cache.

The regular temperature-energetics loader hashes its source bytes, so comment
cleanup changes its expected hash. Its original validation is retained: fresh
reductions use the cleaned code and new campaign caches. The dedicated archive
renderer is restricted to this exact historical cache; it does not accept an
arbitrary old cache or rewrite provenance. The extraction audit confirms that
the copied Julia executable syntax is unchanged apart from documentation.
