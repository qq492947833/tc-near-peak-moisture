# Basin influence and low-frequency structure

Supplementary Data 1 retains the earlier analyses and adds three worksheets. The CSV package contains their source tables under `basin_lowfreq/`. Use `entry_index.csv` for worksheet rows and `figure_data_map.csv` for the 19 estimates shown in Supplementary Fig. 11. Numerical CSV values retain the precision of the source records. Import NA as a literal basin code and empty cells as missing. Excel may display fewer digits.

## Basin influence

Read `basin_influence.csv` by entry ID. ALL uses the original matching criteria. Each deletion omits whole cyclones by genesis basin. EP, NA, NI, SA, SI, SP and WP denote the eastern Pacific, North Atlantic, North Indian, South Atlantic, South Indian, South Pacific and western North Pacific basins. Status distinguishes reportable contrasts, descriptive estimates and inapplicable deletions. Inapplicable rows carry no estimates. A zero count of attempted draws in a detailed log means no draws were requested. A missing interval for an unestimated quantity stays blank. No point fit failed its reporting criteria.

Water transport compares temporary with final departure at the moving 300 km boundary over 500–925 hPa and the following 24 h. The labels original80_unweighted and supported74_unweighted identify the parent designs. Use n_pairs for the retained count. Model rows use the same geographic support as supported74_unweighted. Geography and season enter both overlap models. The second model also uses storm state. Overlap weights are normalised separately by class. The outward contrast includes humidity, relative motion and a class-weight composition term. A positive component increases the temporary-minus-final export difference. Each eligible point fit required convergence, effective sample size of at least 10 per class and maximum absolute fitted standardised mean difference at most 0.1. Ordinary cyclone percentile intervals use 2,000 draws. The WP deletion with storm-state adjustment has one failed fit and uses conditional percentiles of 1,999 valid refits.

BI-WP01 to BI-WP03 describe the original 22 WP pairs with equal cyclone weights and 2,000 paired cyclone draws. The random stream starts at the saved PCG64 state in detail/water_resampling.json. These descriptive within-WP estimates and the 58-pair leave-WP-out estimates have complementary membership. Between-basin effect differences were not tested.

Energy compares recovery with decay at matched winds, 700 hPa, 0–300 km and periods >16 d. The background adjustment reassesses joint support and refits the regression in each resample. Bin pairs have equal weight within events, events within cyclones and cyclones within the retained sample. The fit log has 14,000 records. ALL reuses 2,000 archived baseline fits. Six deletions generated 12,000 successful refits. Of these, 10,000 belong to five applicable adjusted deletions. The NI deletion has two original pairs but no NI member in baseline conditional support. Its 2,000 additional fits document eligibility only. SA has no original observations in these diagnostics.

## Lowfreq spatial contrasts

`lowfreq_spatial_contrasts.csv` contains energy estimates and `lowfreq_temperature_structure.csv` contains temperature estimates. Each row has phase means (rise, decay), their difference (rise minus decay) and, where estimated, 95% cyclone percentile limits. Conversion uses W kg⁻¹ in these files. The plotted multiplier is 10,000. The figure map points to the unscaled source values.

The original transform operates at fixed geographic grid points on temperature departures from the shared cyclone-specific pressure profile. The slow temporal window retains the local time mean. Dry available potential energy (APE) and same-window conversion use multiscale window transform coefficients. Signed temperature comes from multiscale window reconstruction. Regions follow the cyclone centre at each original matched time. Means use spherical grid-cell area. A_original is the original inner estimate. B_common and C_common use identical support in the two regions. D_paired takes the inner-minus-outer contrast and uses the same cyclone draws in both regions. All 165 matched pairs from 115 events in 108 cyclones have full coverage. The apparent extra decimal differences between A_original and B_common reflect numerical precision.

RMS takes the area-weighted root mean square within each record before averaging across matched bins, events and cyclones. pooled_RMS takes the square root after averaging squares across all levels. The eight 100 km bands are descriptive and carry no inferential intervals.

## Basin-lowfreq support

Filter `support.csv` by section for composition, eligibility, fit counts, coverage and source files. The detail directory contains paired identities, weights, coordinates, fit outcomes and support diagnostics. Unit counts can repeat the same cyclone across bins or months. Genesis and diagnostic basins use separate fields. Weight shares describe composition. Signed phase regression contributions are supplied separately in energy/weights.csv. The 48 h cohorts retain their original entry rules. Their records provide sample descriptions only.

Read `native_file` in the spatial support ledger as an identifier for a cyclone-specific derived grid. The replay package documents the location of the numerical arrays. No raw meteorological fields are included.

## Workbook verification

With Python 3 and lxml, run `python archive.py PREVIOUS RELEASE` from the versioned archive code directory. Each argument is a directory containing the workbook and CSV ZIP for the corresponding release. To reproduce the append operation, extract the new CSV package and supply `--append PATH_TO_EXTRACTED/basin_lowfreq` with a separate empty destination as RELEASE. The program verifies the original worksheet XML, original CSV member order and contents, new row identifiers, data cells and figure mapping.
