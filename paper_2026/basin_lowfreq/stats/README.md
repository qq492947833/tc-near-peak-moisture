# Basin influence and low-frequency structure

## Run the numerical replay

Use Python 3.11 (tested with 3.11.7) and the versions in requirements.txt.
From the directory containing this file, run

```sh
python -m pip install -r requirements.txt
python -B replay.py --jobs 2 --out results
```

The release replay ZIP contains the companion `inputs/` directory. When using
the tagged source tree, supply `--inputs PATH_TO_EXTRACTED_STATS_INPUTS`.
Use a fresh results directory for a separate replay. Pass `--verify-only`
with the same paths to check completed results. Leave Python assertions enabled.
The scripts limit nested numerical threads. The jobs setting affects only the
number of independent basin fits running concurrently.

The replay checks the input manifest before calculation. It compares numerical
results with the archived unrounded values, including interval endpoints, actual
support, fit status and weights. `verification.json` records the largest absolute
difference for each table, exact equality, software versions and code checksums.
Finite floating-point values use relative tolerance 2e−11 and absolute tolerance
2e−13 to accommodate linear algebra differences. Missingness, identifiers and
categorical states must match. Use the recorded software environment for the
closest agreement. Read CSV with the literal basin code NA preserved (North
Atlantic). Empty estimate fields retain the status and reason of the analysis.

## Derived inputs and estimands

The original analysis is fixed at [v2.1.7](https://github.com/qq492947833/tc-near-peak-moisture/tree/bd0c50e053b5ca42cf5a9453645adf3e092cb868).
The subset analyses here start with original supports, without the separate
land-contact or ascent-duration restrictions.

* `composition.py` groups frozen unit identities, diagnostic locations, months,
  hemispheres and analysis weights. SIDs may appear in several month cells.
  A genesis-basin deletion removes the full cyclone across all its records.
* `water.py` and `estimators.py` use the original 80 event pairs. The comparison
  is temporary minus final departure over 0–24 h, integrated across the moving
  300 km boundary at 500–925 hPa. Values are reported in 10¹² kg. The raw
  estimator uses the original saved generator state (seed 650117). The separate
  within-WP descriptive contrast uses 22 pairs. Excluding WP retains 58 pairs.
  Both use equal SID weights and 2,000 paired SID draws.
* Geographic support requires at least 10 original pairs per basin and an
  opposite-class neighbour within 10 degrees latitude and 20 degrees
  basin-centred longitude for both members. Support is checked after deletion
  and held fixed within each bootstrap. The two overlap models refit at each
  draw (seed 610102026). Point eligibility requires convergence, finite weights,
  ESS ≥10 per side and maximum absolute fitted-covariate SMD ≤0.1. Both
  physical contributions use the average of class weights. The class-specific
  total also contains a weight-composition term. Failed refits are retained
  in the log. With WP excluded, the state-adjusted limits are conditional on
  1,999 successful refits out of 2,000.
* `run_energy.py`, `report_energy.py` and `_adjusted_legacy_helpers.py` use
  frozen matching and covariates. The contrast is recovery minus decay at
  700 hPa in the >16 d window. The original 165 wind-bin matches represent
  115 events in 108 cyclones. Bins have equal weight within events, events
  within SID and SIDs in the sample. Background support reuses the original
  complete-outcome requirement, phase probability and within-basin convex-hull
  checks, then fits the weighted regression. Bootstrap sampling is by SID
  (2,000 draws, seed 650117). ALL uses the archived adaptive refits, recomputes
  the point estimate and verifies the original interval endpoints. The six
  deletions rebuild support and refit in 12,000 draws. NI contributes two raw
  matches but none to the original conditional point support. Its conditional
  run checks eligibility only. Five applicable deletions contribute 10,000
  refits to the conditional influence analysis. SA is absent throughout.
* `spatial.py` rebuilds the two regions and 100 km descriptive bands from
  108 fixed-grid NPZ files. These contain selected temperature and pressure
  velocity transform coefficients, the slow reconstructed temperature anomaly,
  original masks, grid geometry and the fixed SID reference information.
  For each actual matched time, the script averages using spherical cell area,
  retaining the original 80% minimum valid area rule. Both regions have complete
  area coverage for all 165 matches. At 700 hPa the energy calculations use
  A = c T̂′² / 2 and C = −R T̂′ ω̂ / 70000 (SI units). Signed temperature
  comes from reconstruction. The main RMS is the square root of the area mean
  square within each record, then averaged over bins, events and SIDs.
  pooled_RMS takes the square root after all averages and is labelled separately.
  The inner-minus-outer stage contrast is computed within each matched pair
  and uses simultaneous SID resampling. The descriptive radial series has
  no interval or significance test. Conversion in spatial CSV is W kg⁻¹.
* `inputs/expected` contains validation targets. In the water and energy
  input folders, archived support fields, reference estimates, checks of design
  and stored draws bind the replay to the production analyses. Estimation uses
  pair and grid values. The water support is recomputed from frozen coordinates
  and checked against membership flags. The regression helper is retained from
  `paper_2026/physics/vertical_extension/scripts/_adjusted_legacy_helpers.py`.
  The transport routines retain the v2.1.7 short-return water estimators and
  the original geographic design. Source notices and method references remain
  in the linked repository.

## Upstream derivation

The release replay starts from processed records and spatial fields. It requires
no download of original meteorological fields. For the upstream workflow see
[raw inputs and production order](https://github.com/qq492947833/tc-near-peak-moisture/blob/bd0c50e053b5ca42cf5a9453645adf3e092cb868/RAW_INPUTS.md)
and [third-party notices](https://github.com/qq492947833/tc-near-peak-moisture/blob/bd0c50e053b5ca42cf5a9453645adf3e092cb868/THIRD_PARTY_NOTICES.md).
Use the frozen IBTrACS ALL v04r01 track snapshot (NOAA NCEI, doi:10.25921/82ty-9e16)
and six-hourly ERA5 on the 0.25° grid (Copernicus Climate Data Store,
doi:10.24381/cds.bd0915c6 and doi:10.24381/cds.adbb2d47). The moisture analysis
uses specific humidity, horizontal winds and the original moving tracks and
pressure masks. The energy analysis needs temperature profiles, surface pressure
for masks, and pressure velocity, with additional fields specified in the
production catalogue for the complete upstream calculations.

The production directory is `paper_2026/physics/production/mwt` in the
fixed source tree. See `scripts/run_mwt_sid.py` and
`addendum_20261023/scripts/run_mwt_rise_increment.py`. The fixed geographical
transform uses the original SID reference profile and stability coefficient
for both phases. It uses 1,024 six-hour steps with symmetric extension,
physical normalization and j0 = 5, j1 = 8. The 1,088-step masks include
the original shifted series. The slow reconstruction restores the local time
mean of the temperature departure from the reference profile.

For users who already have the upstream production caches and raw temperature
file, the optional `reconstruct_optional.py PRODUCTION_DIR TEMPERATURE_FILE`
shows and implements the limited MWR derivation and cross-check against the
released grids. Run it with the extracted inputs beside the script. It needs
h5py and the upstream reader dependencies, the original addendum request ledger
and per-SID increment HDF5 files, fixed operator, source package and the local
700 hPa ERA5 temperature series. Preserve their production subdirectory layout.
These upstream files are outside the replay ZIP. The optional step reconstructs
temperature and checks the temperature coefficients against the stored MWT,
retaining the original pressure-velocity coefficients. The standard replay
rebuilds the estimates from the supplied numerical grids.
