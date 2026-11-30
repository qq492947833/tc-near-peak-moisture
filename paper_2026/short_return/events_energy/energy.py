"""Wind-matched contrasts and energy integrals on the original and restricted events."""
from pathlib import Path
import numpy as np
import pandas as pd
import matched_estimators as est
import integral_estimator as integrator

INPUT = Path(__file__).resolve().parent / "inputs"
EVENTS = INPUT / "event_windows.csv"
BINS = INPUT / "energy_wind_bin_pairs.csv"
MATCHED_REF = INPUT / "core_estimates.csv"
INT_REF = INPUT / "REINTENSIFICATION_RATE_INTEGRALS.csv"
INTEGRALS = INPUT / "event_integrals.csv"
MATCH_METRICS = {"APE": ("J kg-1", 1., "J kg-1"), "C_A_to_K": ("W kg-1", 1e4, "10^-4 W kg-1")}
INT_METRICS = ("C_A_to_K", "vertical_input_K_Wkg", "Gamma_K_total")
KEYS = ["sid", "event_id"]
STATS = ["estimate", "ci_lower", "ci_upper"]
SUPPORT = [("variant", "=", "joint_with_transfer"), ("region", "=", "r0_300"),
           ("comparison", "=", "rise_rate_integral"), ("level", "=", "500-850"), ("window", "=", 1)]
def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(frame, filename, out):
    frame.to_csv(out / filename, index=False, lineterminator="\n")


def integral_reference(path):
    data = csv(path)
    for key, _, value in SUPPORT:
        data = data.loc[data[key].eq(value)]
    ref = data.loc[data.metric.isin(INT_METRICS)].set_index("metric", verify_integrity=True)
    assert set(ref.index) == set(INT_METRICS) and (ref.unit == "J kg-1").all()
    return ref


def run(out):
    assert (est.REPS, est.SEED) == (integrator.B, integrator.SEED) == (2000, 650117)
    events, bins = csv(EVENTS), csv(BINS)
    assert not events.duplicated(KEYS).any() and not bins.duplicated(["sid", "event_id", "wind_bin"]).any()
    assert bins.pair_id.is_unique and events.event_id.is_unique
    events["rise_h"] = (pd.to_datetime(events.return_utc, utc=True) - pd.to_datetime(events.trough_utc, utc=True)).dt.total_seconds() / 3600
    assert events.rise_h.notna().all() and (events.rise_h.gt(0) & events.rise_h.mod(6).eq(0)).all()
    units = csv(INTEGRALS)
    for key, _, target in SUPPORT:
        assert units[key].eq(target).all()
    assert set(units.metric) == set(INT_METRICS)
    assert not units.duplicated(KEYS + ["metric"]).any()
    assert (units.valid.to_numpy() == np.isfinite(units.value)).all()
    assert units.unit.eq("J kg-1").all()
    events = events[KEYS + ["trough_utc", "return_utc", "rise_h", "energy_original_member"]].copy()
    events["keep_event_ge12h"] = events.rise_h.ge(12)
    bins = bins.merge(events[KEYS + ["keep_event_ge12h"]], on=KEYS, how="left", validate="many_to_one")
    units = units.merge(events[KEYS + ["keep_event_ge12h", "rise_h"]], on=KEYS, how="left", validate="many_to_one")
    assert bins.keep_event_ge12h.notna().all() and units.keep_event_ge12h.notna().all()
    assert np.allclose(units.rise_h, units.duration_h)
    assert set(events.loc[events.energy_original_member, "event_id"]) == set(bins.event_id)
    assert set(units.event_id) == set(events.event_id)
    for metric in INT_METRICS:
        assert set(units.loc[units.metric.eq(metric) & units.valid,"event_id"]) == set(units.loc[units.metric.eq(INT_METRICS[0]) & units.valid,"event_id"])
    membership = units[units.metric.eq(INT_METRICS[0])][KEYS + ["valid", "failure_reason"]].rename(columns={"valid": "integral_original_member", "failure_reason": "integral_original_failure_reason"})
    events = events.merge(membership, on=KEYS, validate="one_to_one")
    events["integral_ge12h_member"] = events.integral_original_member & events.keep_event_ge12h
    events["matched_ge12h_member"] = events.energy_original_member & events.keep_event_ge12h
    save(events, "energy_event_membership.csv", out)
    matched_ref = csv(MATCHED_REF).set_index("metric", verify_integrity=True)
    int_ref = integral_reference(INT_REF)
    results = []
    for sample in ["original", "rise_ge12h"]:
        # Baseline loop checks every estimate, interval and support before restricted estimates.
        subset = bins if sample == "original" else bins[bins.keep_event_ge12h]
        event_units = units if sample == "original" else units[units.keep_event_ge12h]
        valid = subset[list("rise_" + m for m in MATCH_METRICS) + list("decay_" + m for m in MATCH_METRICS)].notna().all(axis=1)
        assert valid.all()
        ids = subset.sid.to_numpy()
        subevent = subset.event_id.to_numpy()
        w = est.equal_weights(ids, subevent) / subset.sid.nunique()
        if sample == "original":
            np.testing.assert_allclose(w, subset.baseline_weight, rtol=2e-15, atol=0.)
        else:
            bins["ge12h_weight"] = pd.Series(w, index=subset.index)  # Absent weights mark removed bin matches.
        np.testing.assert_allclose(np.sum(w), 1.)
        for metric, (unit, factor, display_unit) in MATCH_METRICS.items():
            a, b = subset["decay_" + metric].to_numpy(), subset["rise_" + metric].to_numpy()
            res, _ = est.raw_calc(ids, subevent, a, b)
            row = dict(analysis="matched_energy", metric=metric, sample=sample, estimate=res["estimate"],
                       ci_lower=res["lower"], ci_upper=res["upper"], n_sid=res["n_sid"],
                       n_events=res["n_events"], n_bin_pairs=res["n_bin_pairs"], unit=unit,
                       comparison="reintensification minus decay in original within-SID 10-kt wind bins",
                       metric_domain="700 hPa; 0-300 km; >16 d", valid_bootstrap=res["valid_bootstrap"],
                       failed_bootstrap=res["failed_bootstrap"], draw_key="", display_factor=factor, display_unit=display_unit)
            np.testing.assert_allclose(np.dot(w, b-a), row["estimate"], rtol=3e-14)
            if sample == "original":
                ref = matched_ref.loc[metric]
                np.testing.assert_allclose([row[k] for k in STATS], ref[["original_estimate","original_ci_low","original_ci_high"]].to_numpy(float), rtol=2e-14, atol=0.)
                assert (row["n_sid"],row["n_events"],row["n_bin_pairs"],row["valid_bootstrap"]) == (ref.original_n_sid,ref.original_n_return_events,ref.original_n_units,ref.original_valid_draws)
            results.append(row)
        for metric in INT_METRICS:
            sub = event_units[event_units.metric.eq(metric)]
            res, _, _ = integrator.summarize_units(sub)
            ref = int_ref.loc[metric]
            assert set(sub.draw_key) == {ref.draw_key}
            row = dict(analysis="actual_rise_integral", metric=metric, sample=sample, **{k:res[k] for k in STATS},
                       n_sid=res["n_sid"],n_events=res["n_events"],n_bin_pairs=None,unit="J kg-1",
                       comparison="signed actual last-minimum-to-return integral; equal events within SID, equal SIDs",
                       metric_domain="500-850 hPa, 0-300 km, 2-16 d; joint_with_transfer",valid_bootstrap=res["n_estimable"],
                       failed_bootstrap=res["n_failed"],draw_key=ref.draw_key if sample == "original" else "",
                       display_factor=1., display_unit="J kg-1")
            if sample == "original":
                np.testing.assert_allclose([row[k] for k in STATS],ref[STATS].to_numpy(float),rtol=2e-14,atol=0.)
                assert (res["n_sid"],res["n_events"],res["n_estimable"]) == (ref.n_sid,ref.n_events,ref.n_estimable)
            results.append(row)
    results = pd.DataFrame(results)
    results["adjustment"] = "unadjusted"
    results["ci_method"] = "2,000 equal-SID cluster resamples; percentile 2.5/97.5%; PCG64 seed 650117"
    results["display_3dp"] = [f"{r.estimate*r.display_factor:+.3f} [{r.ci_lower*r.display_factor:.3f}, {r.ci_upper*r.display_factor:.3f}]" for r in results.itertuples()]
    assert results.valid_bootstrap.eq(2000).all() and results.failed_bootstrap.eq(0).all()
    save(results, "energy_contrasts.csv", out)
    save(bins[KEYS + ["pair_id","wind_bin","baseline_weight","keep_event_ge12h","ge12h_weight"]], "bin_weight_readback.csv", out)
    return events
