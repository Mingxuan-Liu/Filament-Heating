# Problem generator and cooling table

`resistive_TI.cpp` is the maintained Athena++ problem generator.
`cooling_tables/icm_schure_cooling.txt` is the Schure-based cooling table used in
the manuscript, including its low-temperature branch and high-temperature cap.
Its numerical entries match the fiducial `1024_eta8e-4` run's archived table.

This is not a complete Athena++ source tree or a production-run input collection.
Use each simulation's own archived deck and cooling table for analysis. The
problem generator retains its upstream copyright and BSD license notices.
