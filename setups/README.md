# Reference setup and tables

This directory contains the maintained problem-generator reference, cooling and
emissivity tables, and the small input deck used by synthetic reader tests.
It is not a complete Athena++ source tree or a production-run input collection.
Always use each simulation's own archived deck and cooling table for analysis.

`resistive_TI.cpp` is preserved without edits because the temperature-energetics
reducer records its hash as reference provenance. It does not establish which
executable produced a historical run. Table headers retain their scientific
normalizations, original source identities, and generation hashes.
