"""Audit return times and later near-peak occupancy in the frozen wind histories."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
INPUT={
    "ledger": HERE / "inputs/all_return_events.csv",
    "master": HERE / "inputs/main_sid.txt",
    "obs": HERE / "inputs/new_main_observations.csv",
    "intervals": HERE / "inputs/new_intervals.csv",
    "histories": HERE / "inputs/new_main_SID.csv",
    "episodes": HERE / "inputs/new_episodes.csv",
    "departures": HERE / "inputs/new_departures.csv",
    "s3_excluded": HERE / "inputs/S1_excluded40.csv",
    "water": HERE / "inputs/water_members.csv",
    "matched": HERE / "inputs/energy_wind_bin_pairs.csv",
    "integrals": HERE / "inputs/event_integral_additivity.csv",
    "v216_windows": HERE / "inputs/event_windows.csv",
}

def require(test, label):
    if not test:
        raise ValueError(f"Frozen source mismatch: {label}")


def read(key, **options):
    return pd.read_csv(INPUT[key], float_precision="round_trip", **options)


def utc(value):
    return pd.Timestamp(value, tz="UTC") if pd.Timestamp(value).tz is None else pd.Timestamp(value).tz_convert("UTC")


def hours(t2, t1):
    return (t2 - t1) / pd.Timedelta(hours=1)


def audit():
    master = {s.strip() for s in INPUT["master"].read_text(encoding="utf-8-sig").splitlines() if s.strip()}
    roster = read("ledger")
    require(roster.event_id.is_unique and roster[['main_complete','ledger_eligible']].all().all(), 'return roster')
    require(set(roster.sid) <= master, 'frozen SID cohort')
    obs = read("obs", usecols=['sid','time','wind','obs_index'])
    obs['time'] = pd.to_datetime(obs.time, utc=True)
    obs_by_sid = {sid: group.set_index('obs_index').sort_index() for sid,group in obs[obs.sid.isin(roster.sid)].groupby('sid')}
    intervals = read("intervals", usecols=['sid','UTC','valid_6h','valid_h','wind_kt'])
    intervals['UTC'] = pd.to_datetime(intervals.UTC, utc=True)
    intervals_by_sid = {sid:g.set_index('UTC').sort_index() for sid,g in intervals[intervals.sid.isin(roster.sid)].groupby('sid')}
    histories = read("histories").set_index('sid', verify_integrity=True)
    ep = read("episodes")
    episode_counts = ep.groupby('sid').size()
    ep = ep.set_index(['sid','episode_order'], verify_integrity=True)
    deps = read("departures").set_index(['sid','event_id'], verify_integrity=True)
    excluded = set(read("s3_excluded").sid)
    wm = read("water")
    temp = wm.loc[wm.event_class.eq('internal')].set_index(['sid','event_id'],verify_integrity=True)
    final = wm.loc[wm.event_class.eq('final')].set_index('sid',verify_integrity=True)
    wb = read("matched").groupby(['sid','event_id']).pair_id.agg(tuple)
    integrals = read("integrals").set_index(['sid','event_id'],verify_integrity=True)
    windows = read("v216_windows").set_index(['sid','event_id'],verify_integrity=True)
    roster_keys = set(zip(roster.sid, roster.event_id))
    require(roster_keys == set(windows.index), 'published v2.1.6 windows vs frozen return keys')
    require(set(integrals.index) <= roster_keys and set(wb.index) <= roster_keys, 'energy keys')
    rows = []
    for item in roster.itertuples(index=False):
        sid, key = item.sid, (item.sid,item.event_id)
        count_later = int(episode_counts.at[sid] - 1)
        before = ep.loc[(sid,item.return_order)]
        after = ep.loc[(sid,item.return_order+1)]
        ref = ep.loc[(sid,1)]
        dur = int(after.covered_h)
        dep, low, ret = [utc(x) for x in (item.temporary_departure_UTC,item.valley_UTC,item.return_UTC)]
        history = histories.loc[sid]
        observed = obs_by_sid[sid]
        threshold = float(history.genesis_wind + .90 * (history.lmi - history.genesis_wind))
        require(abs(threshold - history.mature_threshold_wind)<1e-10 and abs(threshold-item.near_peak_threshold_kt)<1e-10, f'{key} genesis/LMI threshold')
        require(utc(ref.start_UTC)<=utc(history.lmi_time)<=utc(ref.last_selected_node_UTC), f'{key} first LMI in reference episode')
        require(utc(ref.start_UTC)==utc(history.maturity_time),f'{key} anchored start')
        require(dep==utc(before.interval_end_UTC) and ret==utc(after.start_UTC), f'{key} episode boundaries')
        depkey=(sid,item.departure_event_id)
        require(dep==utc(deps.loc[depkey].t0) and deps.loc[depkey].event_class=='internal',f'{key} departure identity')
        node = observed.loc[item.temporary_departure_obs_index:item.return_obs_index]
        min_mask = node.wind.eq(node.wind.min())
        times = node.time
        require(times.iloc[0]==dep and times.iloc[-1]==ret and times[min_mask].iloc[-1]==low, f'{key} departure, last tied minimum and return')
        require(node.index[min_mask][-1]==item.valley_obs_index and min_mask.sum()==item.minimum_tie_count, f'{key} tied minimum')
        require(times.diff().dropna().eq(pd.Timedelta(hours=6)).all() and node.wind.notna().all(),f'{key} complete six-hour sequence')
        require(node.wind.iloc[:-1].lt(item.near_peak_threshold_kt).all() and node.wind.iloc[-1]>=item.near_peak_threshold_kt, f'{key} below threshold then return')
        near_nodes = intervals_by_sid[sid].loc[ret:utc(after.last_selected_node_UTC)]
        require(near_nodes.valid_6h.all() and near_nodes.wind_kt.ge(item.near_peak_threshold_kt).all() and
                near_nodes.valid_h.sum()==dur==hours(utc(after.interval_end_UTC),ret), f'{key} covered left-end intervals')
        require(hours(ret,low)==item.ascent_duration_h and hours(ret,dep)==item.bridge_duration_h, f'{key} two durations')
        wind_low = float(node.wind.min())
        wind_return = float(node.wind.iloc[-1])
        require(wind_low==item.valley_wind_kt and wind_return==item.return_wind_kt and wind_return-wind_low==item.net_wind_gain_kt,f'{key} winds')
        rise = hours(ret,low)
        sole = count_later==1 and dur==6
        water = depkey in temp.index
        supported = bool(temp.loc[depkey].original_geographic_support) if water else False
        if water:
            waterfinal=final.loc[sid]
            require(utc(temp.loc[depkey].t0)==dep and utc(waterfinal.t0)==utc(item.resolution_UTC)
                    and supported==bool(waterfinal.original_geographic_support),f'{key} paired departures')
        require((sid in excluded)==sole,f'{key} Table S3 exclusion')
        saved = windows.loc[key]
        require((dep,low,ret)==tuple(utc(x) for x in (saved.temporary_departure_utc,saved.trough_utc,saved.return_utc))
                and saved.departure_event_id==item.departure_event_id and bool(saved.water_original_member)==water
                and bool(saved.energy_original_member)==(key in wb.index),f'{key} published v2.1.6 identity')
        rows.append(dict(sid=sid,event_id=item.event_id,return_order=item.return_order,departure_event_id=item.departure_event_id,
            temporary_departure_UTC=dep.isoformat(),valley_UTC=low.isoformat(),return_UTC=ret.isoformat(),
            temporary_departure_obs_index=item.temporary_departure_obs_index,valley_obs_index=item.valley_obs_index,
            return_obs_index=item.return_obs_index,minimum_tie_count=item.minimum_tie_count,
            bridge_duration_h=int(hours(ret,dep)),ascent_duration_h=int(rise),later_episode_order=item.return_order+1,
            later_episode_start_UTC=ret.isoformat(),later_episode_last_legal_node_UTC=utc(after.last_selected_node_UTC).isoformat(),
            later_episode_right_endpoint_UTC=utc(after.interval_end_UTC).isoformat(),later_episode_covered_h=dur,
            sid_later_episode_count=count_later,rise_6h=rise==6,sole_later_episode_6h=sole,
            both_conditions=(rise==6 and sole),keep_rise_ge12h=rise>=12,
            genesis_wind_kt=history.genesis_wind,lmi_wind_kt=history.lmi,near_peak_threshold_kt=item.near_peak_threshold_kt,
            valley_wind_kt=wind_low,return_wind_kt=wind_return,delta_v_return_kt=wind_return-wind_low,
            delta_v_depth_kt=float(item.near_peak_threshold_kt-wind_low),water_original_member=water,
            water_original_common_support=supported,water_final_departure_id=waterfinal.event_id if water else '',
            energy_matched_member=key in wb.index,energy_matched_unit_count=len(wb.get(key,())),
            energy_matched_unit_ids=';'.join(wb.get(key,())),energy_integral_member=key in integrals.index,
            event_source=INPUT['ledger'].name,observation_source=INPUT['obs'].name,episode_source=INPUT['episodes'].name,
            water_source=INPUT['water'].name,matched_source=INPUT['matched'].name,integral_members_source=INPUT['integrals'].name))
    out = pd.DataFrame(rows)
    require(set(out.loc[out.sole_later_episode_6h,'sid'])==excluded,'all S3 exclusions')
    require(out.water_original_member.sum()==len(temp) and out.energy_matched_unit_count.sum()==sum(map(len,wb)),'all original paired units')
    return out


def summarise(events):
    single = events.loc[events.rise_6h].copy()
    rows = []
    def emit(section, measure, statistic, value, unit, n=None):
        rows.append(dict(section=section, measure=measure, statistic=statistic, value=value, unit=unit, denominator_events=n))
    for label, subset in [('all',events),('rise_6h',single),('sole_later_episode_6h',events.loc[events.sole_later_episode_6h]),
                          ('both',events.loc[events.both_conditions]),('rise_ge12h',events.loc[events.keep_rise_ge12h])]:
        emit('population',label,'events',len(subset),'events')
        emit('population',label,'distinct_SID',subset.sid.nunique(),'SID')
    for rise in [False,True]:
        for sole in [False,True]:
            selected = events.loc[events.rise_6h.eq(rise) & events.sole_later_episode_6h.eq(sole)]
            key = f'rise_6h={rise};sole_later_6h={sole}'
            emit('cross_classification',key,'events',len(selected),'events')
            emit('cross_classification',key,'distinct_SID',selected.sid.nunique(),'SID')
    for col in ['delta_v_return_kt','delta_v_depth_kt','bridge_duration_h']:
        arr = single[col].dropna().to_numpy()
        n = len(arr)
        emit('distribution',col,'valid_events',n,'events')
        for statistic,value in zip(['min','Q1','median','Q3','max'],np.quantile(arr,[0,.25,.5,.75,1],method='linear')):
            emit('distribution',col,statistic,value,'h' if col=='bridge_duration_h' else 'kt',n)
        if col=='bridge_duration_h':
            bins = {str(int(k))+' h':arr==k for k in np.unique(arr)}
        else:
            bins = {'le_5_kt':arr<=5,'gt_5_lt_10_kt':(arr>5)&(arr<10),'ge_10_kt':arr>=10}
        for name, mask in bins.items():
            emit('bins',col,name+'_count',int(mask.sum()),'events',n)
            emit('bins',col,name+'_percent',float(100*mask.mean()),'%',n)
    bothsmall=(single.delta_v_depth_kt<=5)&(single.delta_v_return_kt<=5)
    emit('joint','gain_and_depth_le5_kt','count',int(bothsmall.sum()),'events',len(single))
    emit('joint','gain_and_depth_le5_kt','percent',float(100*bothsmall.mean()),'%',len(single))
    return single,pd.DataFrame(rows)


def run(out):
    events=audit()
    single, summary=summarise(events)
    events.to_csv(out/'event_definition_audit.csv',index=False)
    columns=['sid','event_id','departure_event_id','temporary_departure_UTC','valley_UTC','return_UTC','bridge_duration_h',
             'ascent_duration_h','near_peak_threshold_kt','valley_wind_kt','return_wind_kt','delta_v_return_kt',
             'delta_v_depth_kt','sole_later_episode_6h','later_episode_covered_h','minimum_tie_count']
    single[columns].to_csv(out/'short_return_amplitudes.csv',index=False)
    summary.to_csv(out/'short_return_summary.csv',index=False)
    flags=['rise_6h','sole_later_episode_6h','both_conditions','keep_rise_ge12h']
    members=[]
    for flag in flags:
        for sid,group in events.loc[events[flag]].groupby('sid'):
            members.append({'criterion':flag,'sid':sid,'event_ids':';'.join(group.event_id)})
    pd.DataFrame(members).to_csv(out/'criterion_sid_event_lists.csv',index=False)
    return events
