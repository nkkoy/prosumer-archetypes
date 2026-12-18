# Raw data

The scripts need the three yearly half-hourly files of the Ausgrid Solar Home
Electricity dataset (1 July 2010 to 30 June 2013). They are not included in
this repository.

## Where to get them

Ausgrid released the data in 2014 under the Creative Commons Attribution 3.0
Australia licence but no longer hosts them, and the national open-data portal
(data.gov.au) keeps only a metadata record. The files used for the manuscript come
from the archive copy kept by Pierre Haessig, linked from
https://github.com/pierre-haessig/ausgrid-solar-data (the file
`Ausgrid_solar_home_data.zip`).

1. Download `Ausgrid_solar_home_data.zip` from the link on that page.
2. Unzip it into this folder (`data/raw/`). If the yearly files are themselves
   zipped, unzip those too.

The scripts search every folder below `data/raw/` for the three yearly CSV
files, so the folder structure inside does not matter. A file is recognised
by the year span in its name, as in `Solar home 2010-2011.csv`, and by its
column headers. The monthly files in the same archive are not used.

To keep the data elsewhere, run `python run_all.py --data-dir path/to/folder`
or set the environment variable `AUSGRID_DATA_DIR`.

## Checking the files

`scripts/01_pipeline.py` computes the SHA-256 checksum of each yearly file and
reports whether it matches the files used for the manuscript:

| File | SHA-256 |
|---|---|
| `Solar home 2010-2011.csv` | `2fc1f615e22fbd8ec350cdb19f7465d3a038453fc2ffd19473ef1bd38fd28289` |
| `Solar home 2011-2012.csv` | `a7d6abd1369311a5566e00d249141fd8aec28e9faba0bc928788607d961fc8c8` |
| `Solar home 2012-2013.csv` | `e4be46b3c9991c65735a9545319a2f1c33be8e639c75a17a88e0323a8e5098be` |

## Citation for the dataset

E. L. Ratnam, S. R. Weller, C. M. Kellett and A. T. Murray, "Residential load
and rooftop PV generation: an Australian distribution network dataset,"
*International Journal of Sustainable Energy*, 36(8), 787-806, 2017.
https://doi.org/10.1080/14786451.2015.1100196
