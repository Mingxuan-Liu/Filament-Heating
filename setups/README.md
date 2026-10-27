# Problem generator and tables

`resistive_TI.cpp` is the maintained Athena++ problem generator.
`cooling_tables/icm_schure_cooling.txt` is the Schure-based cooling table used in
the paper, including its low-temperature branch and high-temperature cap.
Its numerical entries match the fiducial `1024_eta8e-4` run's archived table.

The files in `emissivity_tables/` supply the Hα and soft-X-ray coefficients used
by `emissivity.jl`. The two `schure_*.txt` source tables are used to derive the
cold-branch ionization fraction when regenerating these coefficients. See the
[table-generation guide](../tools/README.md) for instructions.

Use each simulation's own input deck and cooling table for analysis. The problem
generator retains its upstream copyright and BSD license notices.
