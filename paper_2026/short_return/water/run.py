"""Paired moisture exchange for original returns and ascents lasting at least 12 h."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parent
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
from estimators import WATER, read, water_results, bootstrap_summary, fit_logit, balance, components

REPS = 2000
KEYS = [('out', 'difference'), ('out', 'humidity'), ('out', 'relative_motion'), ('net', 'difference')]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(paths):
    return {str(path): sha(path) for path in paths}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def close(a, b, atol=2e-12):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=True)


def record(metric, sample, adjustment, estimate, low, high, size, valid):
    return dict(domain='moisture', metric=metric, sample=sample, adjustment=adjustment,
                estimate=estimate, ci_low=low, ci_high=high, unit='10^12 kg', n_sid=size,
                n_events=size, n_anchors=2*size, n_pairs=size, n_bin_pairs=None,
                valid_bootstrap=valid, failed_bootstrap=REPS-valid, comparison='temporary minus final departure',
                estimand='moving 300 km boundary; 500–925 hPa; departure to +24 h',
                interval='2.5/97.5 percentile SID bootstrap' if valid == REPS else
                         'conditional percentiles of finite, converged SID refits')


def main(out, event_keys):
    inputs = TASK / "inputs"
    pinned = json.loads((TASK / "input_hashes.json").read_text(encoding="utf-8"))
    paths = [TASK / name for name in pinned]
    before = digest(paths)
    assert all(before[str(TASK / name)] == h for name, h in pinned.items())
    write_json(out / "input_hashes_before.json", pinned)
    meta = json.loads((inputs / "design.json").read_text(encoding="utf-8"))
    names = meta['columns']
    design = read(inputs/'geographical_state_weights_design.csv')
    with np.load(inputs/'common_draws.npz', allow_pickle=False) as cache:
        eligible = cache['sid'].astype(str).tolist()
        original = cache['original_sid'].astype(str).tolist()
        original_common_indices = cache['indices']
    refs = read(inputs/'common_reference.csv').set_index(['model','kind','component'])
    public = read(inputs/'paired_reference.csv').set_index('metric')
    component_data = read(inputs/"flux_components.csv")
    assert component_data.factor.eq(1).all() and component_data.window.eq('0_24h').all()
    fields = ['temporary','final','difference','humidity','relative_motion']
    out_by_sid = component_data[component_data.kind.eq('out')].set_index('sid')[fields] / 1e12
    net_by_sid = component_data[component_data.kind.eq('net')].set_index('sid')[fields] / 1e12
    vals_public = read(inputs/'water_values_kg.csv').set_index('sid').loc[original, WATER] / 1e12
    all_values = np.column_stack((out_by_sid.loc[original,['difference','humidity','relative_motion']],
                                  net_by_sid.loc[original,'difference']))
    close(all_values, vals_public.values)
    events = read(inputs/'event_windows.csv')
    events = events.loc[events.water_original_member].copy()
    assert events.event_id.is_unique and events.sid.is_unique and set(events.sid) == set(original)
    members = read(inputs/'water_members.csv')
    temp = members[members.event_class.eq('internal')].set_index('sid').loc[events.sid]
    final = members[members.event_class.eq('final')].set_index('sid').loc[events.sid]
    assert list(events.departure_event_id) == list(temp.event_id)
    for obs_time, keys in [(events.temporary_departure_utc,temp.t0), (events.final_departure_utc,final.t0)]:
        assert np.array_equal(pd.to_datetime(obs_time, utc=True).values, pd.to_datetime(keys, utc=True).values)
    assert set(temp[temp.original_geographic_support].index) == set(eligible) == set(final[final.original_geographic_support].index)
    rise = (pd.to_datetime(events.return_utc, utc=True)-pd.to_datetime(events.trough_utc, utc=True)).dt.total_seconds()/3600
    assert np.isfinite(rise).all() and rise.gt(0).all() and rise.mod(6).eq(0).all()
    events['final_departure_event_id'] = final.event_id.to_numpy()
    events['rise_hours'] = rise
    events['common_support'] = events.sid.isin(eligible)
    events['keep_ge12h'] = rise.ge(12)
    events['reason'] = np.where(events.keep_ge12h, 'retained', 'last_minimum_to_return_below_12h')
    # Match the departure IDs and times against the track-derived return records.
    audit=read(event_keys)
    ev=audit.loc[audit.water_original_member].set_index(['sid','event_id'],verify_integrity=True)
    idx=pd.MultiIndex.from_frame(events[['sid','event_id']])
    assert set(ev.index)==set(idx)
    ev=ev.loc[idx]
    for original_col,audit_col in [('departure_event_id','departure_event_id'),
                                  ('final_departure_event_id','water_final_departure_id'),
                                  ('rise_hours','ascent_duration_h'),('keep_ge12h','keep_rise_ge12h'),
                                  ('common_support','water_original_common_support')]:
        assert np.array_equal(events[original_col].to_numpy(),ev[audit_col].to_numpy()),audit_col
    for original_col,audit_col in [('temporary_departure_utc','temporary_departure_UTC'),
                                  ('trough_utc','valley_UTC'),('return_utc','return_UTC')]:
        assert np.array_equal(pd.to_datetime(events[original_col],utc=True).values,
                              pd.to_datetime(ev[audit_col],utc=True).values),audit_col
    events[['sid','event_id','departure_event_id','final_departure_event_id','trough_utc','return_utc','rise_hours',
            'common_support','keep_ge12h','reason']].to_csv(out/'membership.csv', index=False)
    support = []
    for name, subset in [('original_pairs',events),('original_common_support',events[events.common_support])]:
        for stage, e in [('original',subset),('rise_ge12h',subset[subset.keep_ge12h]),('excluded_rise_lt12h',subset[~subset.keep_ge12h])]:
            support.append(dict(domain='moisture',support=name,sample=stage,n_sid=e.sid.nunique(),
                                n_events=e.event_id.nunique(),n_anchors=2*len(e),n_pairs=len(e),n_bin_pairs=None))
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    order = sorted(original)
    assert order == original
    kept_set = set(events.loc[events.keep_ge12h,'sid'])
    selected = [sid for sid in eligible if sid in kept_set]
    # Replay the public original estimator and compare all three full-precision scalars before filtering.
    rows = []
    original_results = water_results(events.assign(water_retained=True))
    for src in (v for v in original_results if v['sample']=='original'):
        metric = src['metric']
        ref = public.loc[metric]
        summary = [src[x] for x in ('estimate','ci_low','ci_high')]
        close(summary, ref[['original_estimate','original_ci_low','original_ci_high']].astype(float))
        rows.append(record(metric,'original','unadjusted_all_pairs',*summary,src['n_sid'],REPS))
    original_fit = fit_logit(design[names].to_numpy(float),design.event_class.eq('internal').to_numpy(int))
    close(original_fit['coef'],meta['fit']['coef'],1e-10)
    close(original_fit['prob'],design.propensity.to_numpy(float))
    assert np.array_equal(original_common_indices,np.random.default_rng(610102026).integers(0,len(eligible),(REPS,len(eligible))))
    fit_spec = {'fixed_common_support':True,'bootstrap_seed':610102026,'full_design_columns': names,
                'fit_implementation':'estimators.py:fit_logit','component_function':'estimators.py:components'}
    with np.load(inputs/'common_draws.npz',allow_pickle=False) as bank:
        for model, status in [('supported74_unweighted','unadjusted_common_support'),('geographical_state','fully_adjusted_common_support')]:
            assert np.array_equal(bank['sid'].astype(str),eligible) and np.array_equal(bank['indices'],original_common_indices)
            values = vals_public.loc[eligible].values
            n = len(eligible)
            if model == 'geographical_state':
                weights = design.class_normalized_weight.to_numpy(float)
                assert list(design.sid[:n]) == list(design.sid[n:]) == eligible
                wd, wt = weights[:n], weights[n:]
                wp = (wd+wt)/2
                out_x = out_by_sid.loc[eligible].values
                net_x = net_by_sid.loc[eligible].values
                points = [wt@out_x[:,0]-wd@out_x[:,1],wp@out_x[:,3],wp@out_x[:,4],wt@net_x[:,0]-wd@net_x[:,1]]
            else:
                points = values.mean(0)
            for j,(kind,key) in enumerate(KEYS):
                if model=='geographical_state' and key=='difference':
                    key='adjusted_difference'
                metric = WATER[j]
                boot = bank[f'{model}|{kind}|{key}']
                ref = refs.loc[(model,kind,key)]
                valid = np.isfinite(boot)
                ci = np.quantile(boot[valid],[.025,.975])
                close([points[j],*ci],ref[['estimate','ci_low','ci_high']].astype(float))
                assert valid.sum() == int(ref.valid_draws)
                rows.append(record(metric,'original',status,points[j],*ci,n,int(valid.sum())))
    for src in water_results(events.assign(water_retained=events.keep_ge12h)):
        if src['sample']=='restricted':
            rows.append(record(src['metric'],'rise_ge12h','unadjusted_all_pairs',src['estimate'],
                               src['ci_low'],src['ci_high'],src['n_sid'],REPS))
    n = len(selected)
    indices = np.random.default_rng(610102026).integers(0,n,(REPS,n))
    for metric in WATER:
        z = bootstrap_summary(vals_public.loc[selected,metric].to_numpy(),indices)
        assert z['status']=='COMPUTED'
        rows.append(record(metric,'rise_ge12h','unadjusted_common_support',z['estimate'],z['low'],z['high'],n,REPS))
    sub = design[design.sid.isin(selected)].reset_index(drop=True)
    X = sub[names].to_numpy(float)
    y = sub.event_class.eq('internal').to_numpy(int)
    assert list(sub.sid.iloc[:n]) == list(sub.sid.iloc[n:]) == selected and not y[:n].any() and y[n:].all()
    f = fit_logit(X,y)
    w = np.where(y==1,1-f['prob'],f['prob'])
    ess = [float(w[y==k].sum()**2 / (w[y==k]**2).sum()) for k in (0,1)]
    bal = balance(X,y,w,names)
    bal.to_csv(out/'restricted_balance.csv',index=False)
    max_smd = float(bal.smd.abs().max())
    accepted = bool(f['success'] and min(ess)>=10 and max_smd<=.1 and np.isfinite(w).all())
    outward = out_by_sid.loc[selected].to_numpy()
    inward_net = net_by_sid.loc[selected].to_numpy()
    def evaluate(weights):
        z = components(weights, n, outward)
        return np.array([z[0], z[1], z[2], components(weights, n, inward_net)[0], z[3]])
    point = evaluate(w) if accepted else np.full(5,np.nan)
    draws = np.full((REPS,5),np.nan)
    fit_log = []
    for k,ix in enumerate(indices):
        counts=np.bincount(ix,minlength=n).astype(float)
        multiplicity=np.r_[counts,counts]
        r=fit_logit(X,y,multiplicity)
        weights=np.where(y==1,1-r['prob'],r['prob'])*multiplicity
        reason=''
        if not r['success']:
            reason='no_finite_converged_MLE' if r['max_abs_eta']>40 else 'logit_nonconvergence'
        elif min(weights[:n].sum(),weights[n:].sum())<=1e-9:
            reason='no_overlap_mass'
        if not reason:
            draws[k]=evaluate(weights)
        fit_log.append(dict(draw=k,valid=not reason,reason=reason,rank=r['rank'],columns=r['columns'],
                            iterations=r['iterations'],max_abs_eta=r['max_abs_eta'],gradient=r['gradient'],
                            distinct_sid=int((counts>0).sum())))
    info = pd.DataFrame(fit_log)
    valid = info.valid.to_numpy(bool)
    assert np.array_equal(np.isfinite(draws).all(1),valid)
    if accepted:
        close(point[0],point[1]+point[2]+point[4])
    close(draws[valid,0],draws[valid,1]+draws[valid,2]+draws[valid,4])
    info.to_csv(out/'restricted_refit_status.csv',index=False)
    np.savez_compressed(out/'restricted_refits.npz',sid=np.array(selected),indices=indices,estimates=draws)
    for j,metric in enumerate(WATER):
        ci = np.quantile(draws[valid,j],[.025,.975]) if accepted and valid.any() else (np.nan,np.nan)
        rows.append(record(metric,'rise_ge12h','fully_adjusted_common_support',point[j],*ci,n,int(valid.sum())))
    results=pd.DataFrame(rows)
    for col in ('estimate','ci_low','ci_high'):
        results[col+'_display']=results[col].map(lambda x:f'{x:.3f}' if np.isfinite(x) else '')
    results['status']='accepted'
    if not accepted:
        ineligible=results['sample'].eq('rise_ge12h') & results.adjustment.eq('fully_adjusted_common_support')
        results.loc[ineligible,'status']='point_ineligible_original_overlap_weight_criteria'
        results.loc[ineligible,'interval']='NA: original point acceptance failed; refits counted only'
    results.to_csv(out/'results.csv',index=False)
    after=digest(paths)
    assert before==after
    write_json(out/'input_hashes_after.json',pinned)
    diag = dict(fit_spec, n_sid=n, point_accepted=accepted, point_success=bool(f['success']), point_rank=int(f['rank']),
                ess_decay=ess[0],ess_temporary=ess[1],max_abs_smd=max_smd,
                point_criteria='original success, ESS >=10 each class, max abs SMD <=0.1, finite weights',
                bootstrap_criteria='finite converged unpenalized MLE and both class overlap masses >1e-9; rank recorded separately',
                attempted=REPS,valid=int(valid.sum()),failed=int((~valid).sum()),
                failure_reasons=dict(Counter(info.loc[~valid,'reason'])),rank_deficient_draws=int((info['rank']<info['columns']).sum()),
                export_weight_composition=float(point[4]) if accepted else None,
                export_weight_composition_ci=np.quantile(draws[valid,4],[.025,.975]).tolist() if accepted and valid.any() else None,
                input_count=len(before),inputs_unchanged=before==after,independent_event_key_and_time_check=True,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                raw80_seed='650117; archived original RNG stream checkpoint',
                source_archive='v2.1.6', restricted_population='original paired return passes last minimum to return >=12h',
                unit='10^12 kg', uncertainty='percentiles conditional on accepted refits where any attempts failed')
    write_json(out/'run.json',diag)
    print(results[['metric','sample','adjustment','estimate_display','ci_low_display','ci_high_display','n_sid','valid_bootstrap']].to_string(index=False))
    print(json.dumps(diag,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--events', type=Path, default=TASK/'inputs/event_keys.csv')
    args = p.parse_args()
    out = args.out.resolve()
    if out == TASK or (TASK/'inputs') in (out, *out.parents):
        raise ValueError('Select a separate output directory')
    out.mkdir(parents=True,exist_ok=True)
    tmp=out/'tmp'
    tmp.mkdir(exist_ok=True)
    for key in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR'):
        os.environ[key]=str(tmp)
    main(out, args.events)
