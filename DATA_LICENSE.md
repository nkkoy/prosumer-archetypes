# Data licence and attribution

## Raw data (not included)

The analysis uses the Ausgrid Solar Home Electricity dataset, half-hourly
readings for 300 gross-metered solar households from 1 July 2010 to 30 June
2013. The data were released by Ausgrid in 2014 under the Creative Commons
Attribution 3.0 Australia licence
(https://creativecommons.org/licenses/by/3.0/au/) and are described in

> E. L. Ratnam, S. R. Weller, C. M. Kellett and A. T. Murray, "Residential load
> and rooftop PV generation: an Australian distribution network dataset,"
> *International Journal of Sustainable Energy*, 36(8), 787-806, 2017.
> https://doi.org/10.1080/14786451.2015.1100196

Ausgrid no longer hosts the files. The unmodified original files used here
were obtained from the archive copy kept by Pierre Haessig
(https://github.com/pierre-haessig/ausgrid-solar-data). This repository does
not redistribute them; see `data/raw/README.md`.

## Results produced by the code

The files the scripts write to `outputs/` and `figures/` are derived from the
Ausgrid data (daily features, household summaries, memberships, rankings and
figures). When you share or reuse them, please cite this repository (see
`CITATION.cff`) and keep the attribution to the source data:

> Contains data derived from the Ausgrid Solar Home Electricity dataset,
> © Ausgrid, licensed under CC BY 3.0 AU. The data were transformed for this
> analysis.

## Code

The code is released under the MIT licence; see `LICENSE`.
