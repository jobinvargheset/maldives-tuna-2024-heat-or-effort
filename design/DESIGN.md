# Paper 93 design, version 1.0, FROZEN 18 Dec 2026 (approved by the user with "Yes, approve both"; v0.1 kept as DESIGN_v0.1.md)

**Working title:** Heat, effort or bait? Testing explanations for the 2024 collapse of the Maldivian tuna catch with government statistics and ocean data.
**Journals:** Fisheries Research; ICES Journal of Marine Science; Ocean & Coastal Management (quartiles to confirm).

## What changed after reading the IOTC 2026 report (WPTT28 DP, report para 13 and 23–24; paper WPTT28(DP)-09, Shimal et al.)
- The IOTC working party *noted* the ~30% fall in Maldivian bait-boat skipjack catch in 2024 and recorded that it "was attributed to" higher sea surface temperature. No test is reported.
- The standardised logbook catch-rate index (Bayesian, vessel length, region, quarter; 1995–2025) also fell in 2024 and rose in 2025. So the fall is not only fewer trips. The quarterly index values are published in the paper's appendix; we use them as a second outcome (cited, not re-estimated).
- So our contribution: the first *published test* we know of whether the ocean-heat explanation fits the data, using public government data plus the IOTC index. Never "first study".

## Data (all on disk, 18 Dec 2026)
- Yearbook 9.4 monthly national catch 2011–2025 (180 months; 8 editions agree); 9.5/9.6/9.9 species and gear; 9.8/9.10 trips and catch by atoll 2017, 2020–2025.
- NOAA OISST v2.1 monthly 0.25°, 2°S–8°N, 71–76°E, 1991–2025 (PSL THREDDS subset, 1.5 MB). Anomaly = month minus its 1991–2020 mean, averaged over the box.
- NOAA Coral Reef Watch Maldives virtual station, daily SST anomaly and DHW 1985–2026 (1.3 MB).
- ONI (NOAA CPC, ERSST v6) and DMI (NOAA PSL, HadISST) monthly.
- IOTC-2026-WPTT28(DP)-09 appendix: quarterly log skipjack index 1995–2025 (124 quarters).

## Pre-specified tests (α = 0.05, two-sided unless stated)
- **H1 (monthly sensitivity, primary).** log catch_t = month effects + natural spline of time (4 df) + β·SSTA_t + γ·ONI_t + δ·DMI_t + e_t, 2011–2025, Newey–West SE (12 lags). Primary quantity β (per °C). Sensitivity: SSTA lags 1 and 2 (Holm over lags 0–2); **same model excluding 2024** (does the link exist without the event?); moving-block bootstrap (block 12) CI for β.
- **H1b (catch rate, IOTC index).** Quarterly log index on quarter effects + spline of time (4 df) + SSTA, ONI, DMI (quarterly means), 1995–2025, Newey–West (4 lags). Same 2024-excluded check.
- **H2 (was 2024 predictable?).** Fit on 2011–2023: M0 = month + trend; M1 = M0 + SSTA + ONI + DMI. Predict 2024 monthly, sum to annual. Share of the 2024 shortfall explained = (M0 pred − M1 pred)/(M0 pred − observed). Interval: residual moving-block bootstrap (2,000). Same for 2025 recovery. Also report a simple threshold: is 2024's SSTA the highest annual mean in 1991–2025?
- **H3 (surface vs deep gear).** Δlog 2023→2024 of pole-and-line skipjack vs handline yellowfin; compare the difference with the same difference in every other available year pair (empirical rank). "Fish went deeper" predicts handline falls less.
- **H4 (atolls).** 2023→2024 Δlog(catch per trip) by atoll (20 atolls) vs nearest-cell SSTA change (Spearman, permutation p). Low power stated; atoll centres approximate; fishing is offshore.
- Descriptive: DHW 2024 vs earlier years; trips 2018–2025; fuel price beside trips if Table 17.10 allows.

## Decisions fixed now
- Spline df 4 and NW lags fixed; no model search. Any extra analysis is labelled exploratory.
- If H1 holds only because of 2024, the paper says the link rests on one event.

## Figures planned
1. Map: atolls, OISST box, 2024 catch change. 2. Monthly catch 2011–2025 with the gap shaded and M0/M1 predictions. 3. SSTA, DHW, ONI, DMI 2011–2025. 4. IOTC index vs SSTA. 5. Gear and species 2022–2025 (H3). 6. Atoll decomposition and H4 scatter. 7. 3D surface: predicted catch by month and SSTA. Equations in Methods.

## What the Government of Maldives should / should not do: written from results.
