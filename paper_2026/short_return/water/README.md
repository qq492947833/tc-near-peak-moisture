# Paired moisture exchange

Run from the root of the short-return replay package.

~~~sh
python -B water/run.py --out results/water
~~~

The optional argument `--events FILE` accepts the complete track-derived event audit produced by the events/energy replay. Without that argument the code uses the same event keys and timestamps for the 80 original moisture pairs from `inputs/event_keys.csv`. Original and retained membership, all point estimates and intervals, overlap-weight diagnostics, and the status of every refit are written inside the selected output directory.

The comparison uses the original temporary and final departure of each cyclone, integrated over 0–24 h, 500–925 hPa and the moving 300 km boundary. The filter uses elapsed time from the last intervening wind minimum to the observed near-peak return. Forty-two of the 80 original pairs and 37 of the 74 original common-support pairs have at least 12 h of ascent. Both sides of a pair remain together. No land-contact restriction is applied.

The 80-pair estimator uses 2,000 equal-SID bootstrap draws from the original saved PCG64 state. The common-support bootstrap uses 2,000 equal-SID draws with seed 610102026. Each full adjustment refit uses the original 12-column geographic, seasonal and storm-state design and normalises overlap weights within each class. The total outward contrast uses class-specific weights. Paired humidity and relative-motion contributions use the mean of the two normalised weight vectors. Their sum and the accompanying weight-composition contribution give the weighted total.

For the 37-pair restricted fit, the prespecified reporting criteria include convergence, finite weights, effective sample size of at least 10 in each class and maximum absolute fitted standardised mean difference of at most 0.1. Effective sample sizes are 9.682 for temporary and 10.159 for final departure. All four adjusted point estimates and intervals are therefore empty in `results.csv`, with a status field identifying the unmet criterion. The refit log includes 1,111 usable and 889 failed fits among 2,000 attempts. Rank-deficient draws are recorded separately and can overlap failure counts.

## Frozen inputs

| File in `inputs/` | Contents and source |
|---|---|
| `event_windows.csv`, `water_members.csv`, `water_values_kg.csv`, `resampling.json` | Event and anchor identities, full-precision paired contrasts and the bootstrap state from the [v2.1.6 land-contact replay](https://github.com/qq492947833/tc-near-peak-moisture/releases/tag/v2.1.6). The event-window file is restricted to the 80 original moisture events and the columns needed here. |
| `event_keys.csv` | Track-derived return identities, times, common-support membership and ascent rule for the same original events. |
| `flux_components.csv` | Frozen 0–24 h outward and net class-specific totals and paired decomposition terms in kg, retaining the original full-precision source fields. |
| `geographical_state_weights_design.csv`, `design.json` | Original common-support design, fitted probabilities, class-normalised point weights, covariate ordering and coefficients. |
| `common_draws.npz` | Original SID order and finite/failed draws for the four targets with and without adjustment on the 74-pair sample. Retains the eight synchronised component arrays and the original common-support resampling indices. |
| `paired_reference.csv`, `common_reference.csv` | Original archived point estimates, interval endpoints and, for common support, valid-draw counts used to verify baseline reproduction. |

`estimators.py` provides the original paired bootstrap, IRLS overlap-weight and decomposition functions. The calculation was checked with Python 3.11.7, NumPy 1.26.4, pandas 2.1.4 and SciPy 1.11.4 using one BLAS thread. `input_hashes.json` lists SHA-256 digests by relative filename. All units in `results.csv` are 10¹² kg, with the contrast calculated as temporary minus final departure.
