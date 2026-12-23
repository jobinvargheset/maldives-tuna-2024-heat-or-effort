# Heat or effort? The 2024 collapse of the Maldivian tuna catch

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25579444.svg)](https://doi.org/10.5281/zenodo.25579444)

Code, processed data and results for the manuscript by Jobin Varghese (Villa College).

## Contents
- `design/DESIGN.md`: design frozen on 18 December 2026, before any model was fitted
- `data/processed/`: monthly catch, gear, atoll, ocean and catch-rate tables used by the tests
- `data/raw/paper93/`: NOAA inputs (OISST v2.1, Coral Reef Watch, ONI, DMI)
- `results/paper93/`: result tables

## Run order
`49` planned tests, `50` exploratory lags, `53` later checks (exploratory), `81` figures. Scripts 49 and 53 use 2,000 bootstrap draws and take several minutes. Python with numpy, pandas, scipy, statsmodels, patsy and matplotlib.

`48` rebuilds the processed tables. It needs the Statistical Yearbook of Maldives tables (statisticsmaldives.gov.mv), which are not redistributed here. The quarterly catch-rate index comes from Shimal et al. (2026), IOTC-2026-WPTT28(DP)-09; cite that paper when using it.

Sources and terms of the data: `DATA_SOURCES.md`. Code licence: MIT.
