# Event durations and energy estimates

Run from the replay bundle root:

~~~sh
python -B events_energy/run.py --out results/events_energy
~~~

The 133 frozen returns are keyed by SID and event ID. Event times, intervening wind observations and valid six-hour coverage of later near-peak episodes reproduce the original threshold crossings. The rise begins at the last tied minimum and ends at the actual return to the threshold, calculated as genesis wind plus 0.90 times the lifetime gain. A 6 h rise and a sole later near-peak episode with 6 h of occupancy are recorded separately.

The event audit retains source basenames and observation indices. The wind, interval, episode, departure and history files contain the records and columns needed for these returns. The membership columns link each event to its originally selected moisture pair, matched energy units and available recovery integrals. The observation subsets and all retained input columns preserve original order and precision. Input filenames, source hashes and subset hashes are in [input_sources.csv](input_sources.csv).

The matched-energy estimator uses the original 700 hPa, 0–300 km, >16 d within-cyclone 10 kt wind-bin matches. Winds are matched once in the source analysis. Bins are averaged within each retained event, events within SID and then SIDs equally. Both groups use the original matched estimator from [v2.1.6](https://github.com/qq492947833/tc-near-peak-moisture/blob/v2.1.6/paper_2026/land_contact/estimators.py). APE differences are in J kg⁻¹ and conversion-rate differences in W kg⁻¹. The display multiplier for the latter is 10,000. The bin-weight output lists the original and restricted weights of each match.

Recovery integrals use the original event-level records for the 2–16 d window over 0–300 km and 500–850 hPa. Each event covers its own last-minimum-to-return interval. The three metrics share the original joint support mask. The interval duration, stored integral, validity, reason for missing values and support key are retained in event_integrals.csv. The routine first averages valid events within SID, then applies equal-SID weighting. All three integral metrics are in J kg⁻¹. These measurements describe cumulative amounts over the observed durations.

Both energy estimators use 2,000 SID bootstrap resamples, percentile intervals and seed 650117. The energy baseline rows are checked against the frozen sample counts, estimates and intervals before applying the ≥12 h filter. The final check compares each generated CSV with its reference digest after normalizing line endings. Python 3.11.7, NumPy 1.26.4 and pandas 2.1.4 reproduce these files. No gridded fields are required.

