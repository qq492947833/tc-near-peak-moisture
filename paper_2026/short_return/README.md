# Near-peak returns with ascents of at least 12 h

The v2.1.7 archive restricts the original event set to ascents lasting at least 12 h from the **last occurrence of the intervening wind minimum** to the observed return to the near-peak threshold. The threshold is the genesis wind plus 0.90 times the gain from genesis to lifetime maximum intensity. The selection applies to each return within a cyclone. A cyclone with both short and longer ascents contributes its eligible events.

Of the 133 returns in 123 cyclones, 64 returns in 60 cyclones lasted one six-hour interval from the last minimum. Only 23 of those 64 also had a departure-to-return interval of 6 h. The new selection retains 69 events in 68 cyclones. Table S3 addresses a separate question by removing 40 entire cyclones whose sole later near-peak episode lasted 6 h. The two six-hour conditions coincide for 15 events in 15 cyclones.

## Reproduction

Extract the standalone package and run the following commands from the directory containing this file. The tested environment uses Python 3.11.7. The package includes the frozen event, matched-unit, response and design inputs.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py --out results
```

To compare reconstructed event identities, estimates, intervals and adjustment eligibility directly with the public CSV archive, download [Supplementary_Data_1_CSV.zip](https://github.com/qq492947833/tc-near-peak-moisture/releases/download/v2.1.7/Supplementary_Data_1_CSV.zip) and run:

```sh
python -B reproduce.py --out results --archive Supplementary_Data_1_CSV.zip
```

The [event and energy code](events_energy/README.md) reconstructs the last-minimum times, both six-hour criteria, wind amplitudes and diagnostic membership from the frozen tracks and original event and interval records. It retains the original 10 kt wind-bin matches, averages bins within events and events within cyclones, then weights cyclones equally. The wind-matched analysis retains 63 cyclones, 64 events and 114 of the original 165 matched units. Three recovery integrals retain 69 events in 68 cyclones and cover each event's own ascent interval. All three are reported in J kg⁻¹.

The [moisture code](water/README.md) retains the original temporary and final departures for each pair. Of the original 80 pairs, 42 qualify. Of 74 original common-support pairs, 37 qualify. Each core diagnostic uses 2,000 cyclone bootstrap draws. In the restricted adjusted fit the effective sample sizes were 9.682 and 10.159 for temporary and final departures, respectively. The prespecified minimum was 10 per side. Adjusted estimates and limits are empty with an explicit eligibility status. Of 2,000 refits, 1,111 were usable and 889 failed.

## Finding the results

| Supplementary Data 1 worksheet | CSV member | Entries |
| --- | --- | --- |
| Short-return contrasts | `short_return/contrasts.csv` | SR-C01 to SR-C04, unadjusted moisture. SR-C05 and SR-C06, wind-matched dry APE and conversion. The suffixes `-O` and `-R` identify the original and restricted samples. |
| Short-return support | `short_return/support.csv` | SR-S01-R, 69 retained events and 68 cyclones. SR-S06 to SR-S09, both six-hour criteria, their overlap and the complete six-hour departure interval. SR-S10, adjusted-fit eligibility and refit counts. |
| Short-return event audit | `short_return/event_audit.csv` | SR-E- followed by the original return ID. Each entry links event timing, amplitudes, threshold, both six-hour criteria and diagnostic membership. |

The `short_return/entry_index.csv` member gives the worksheet row and CSV member for every new identifier. The three later integral contrasts and both adjustment levels are included in the contrasts table. Conversion-rate estimates are stored in W kg⁻¹. A display factor of 10,000 gives the coefficient in units of 10⁻⁴ W kg⁻¹.

The [v2.1.6 scientific archive](https://github.com/qq492947833/tc-near-peak-moisture/releases/tag/v2.1.6) contains the original and land-contact results. v2.1.7 appends this event-duration sensitivity to Supplementary Data 1.

