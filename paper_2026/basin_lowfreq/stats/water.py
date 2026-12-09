from common import *
import time,estimators as wet
bg=D=wet.DATA
root=OUT/'water'
root.mkdir(exist_ok=True)
models=['geographical','geographical_state']
BASIN_INTERACTIONS=False
inputs=[Path(__file__),Path(wet.__file__),HERE/'common.py']+sorted(bg.iterdir())
hashes={x.name:sha(x) for x in inputs}
def write(df,p):
 t=p.with_suffix('.part');df.to_csv(t,index=False,encoding='utf-8-sig');os.replace(t,p)
def raw_water(values):
 rule=json.loads((wet.DATA/'resampling.json').read_text());rng=np.random.default_rng()
 rng.bit_generator.state=rule['water_original_bank_initial_state']
 ix=rng.integers(0,len(values),(rule['draws'],len(values)))
 return {k:wet.bootstrap_summary(values[k].to_numpy()/1e12,ix) for k in wet.WATER}
def save(o,p):
 tmp=p.with_suffix('.part');tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf8');os.replace(tmp,p)
def event_design(e,state=False,old=False):
    if BASIN_INTERACTIONS and not old:
        cols=[];names=[]
        for b in sorted(e.basin_genesis.unique()):
            mask=e.basin_genesis.eq(b).to_numpy(float)
            for label,values in [('intercept',np.ones(len(e))),('absolute_latitude',np.abs(e.lat)),('basin_centred_longitude',e.lon_local),('month_sin',e.month_sin),('month_cos',e.month_cos)]:
                cols.append(mask*np.asarray(values));names.append('basin_'+b+':'+label)
        if state:
            for label,values in [('wind_t0_kt',e.wind_t0_kt),('log1p_age_h',np.log1p(e.age_h)),('past24windchange',e.delta_v24_backward),('land_contact',e.land_contact)]:
                cols.append(np.asarray(values));names.append(label)
        return np.column_stack(cols),names
    if old:
        names=['intercept','latitude','lon_sin','lon_cos','month_sin','month_cos','wind_t0_kt','log1p_age_h','past24windchange','land_contact']
        X=np.c_[np.ones(len(e)),e.lat,np.sin(np.deg2rad(e.lon)),np.cos(np.deg2rad(e.lon)),e.month_sin,e.month_cos,e.wind_t0_kt,np.log1p(e.age_h),e.delta_v24_backward,e.land_contact]
    else:
        names=['intercept','absolute_latitude','basin_centred_longitude','month_sin','month_cos']
        X=np.c_[np.ones(len(e)),np.abs(e.lat),e.lon_local,e.month_sin,e.month_cos]
        if state:
            names+=['wind_t0_kt','log1p_age_h','past24windchange','land_contact']
            X=np.c_[X,e.wind_t0_kt,np.log1p(e.age_h),e.delta_v24_backward,e.land_contact]
    levels=sorted(e.basin_genesis.unique())
    for b in levels[1:]:names.append('basin_'+b);X=np.c_[X,e.basin_genesis.eq(b).astype(float)]
    return np.asarray(X,float),names
ev=wet.read(bg/'event_support_membership.csv')
raw=wet.read(wet.DATA/'water_values_kg.csv').set_index('sid').sort_index()
flux=wet.read(wet.DATA/'flux_components.csv')
ref=wet.read(D/'D_estimates.csv').set_index(['model','kind','component'])
assert ev.groupby('sid').size().eq(2).all() and ev.groupby('sid').basin_genesis.nunique().eq(1).all() and set(raw.index)==set(ev.sid)
def support(ex):
 e=ev[ev.basin_genesis!=ex].copy()
 e['enough']=False;e['near']=False
 for basin,t in e.groupby('basin_genesis'):
  a=t[t.event_class=='internal'];f=t[t.event_class=='final']
  ok=(abs(a.lat.values[:,None]-f.lat.values)<=10)&(abs(a.lon_local.values[:,None]-f.lon_local.values)<=20)
  e.loc[a.index,'near']=ok.any(1);e.loc[f.index,'near']=ok.any(0)
  e.loc[t.index,'enough']=t.sid.nunique()>=10
 e['include']=(e.near.astype(bool)&e.enough.astype(bool)).groupby(e.sid).transform('all')
 assert e.include.equals(e.selected_pair) and (e.near==e.neighbour_available).all() and (e.enough==e.basin_eligible).all()
 return e.sort_values(['event_class','sid'])
def run(ex):
 p=root/ex;p.mkdir(exist_ok=True);cp=p/'done.json'
 if cp.exists():
  c=json.loads(cp.read_text())
  if c['inputs']==hashes and all((p/k).is_file() and sha(p/k)==v for k,v in c['outputs'].items()):return
 start=time.time();e=support(ex);sub=e[e.include].reset_index(drop=True)
 ids=sorted(e.sid.unique());sel=sorted(sub.sid.unique());n=len(sel)
 assert sub.sid.tolist()==sel+sel
 audit=ev[['sid','event_class','event_id','basin_genesis','t0','support_reason']].copy()
 audit['raw']=audit.sid.isin(ids);audit['common']=audit.sid.isin(sel);audit.loc[~audit.raw,'support_reason']='excluded_genesis_basin'
 write(audit.assign(excluded_basin=ex),p/'membership.csv')
 ix=np.random.default_rng(610102026).integers(0,n,(2000,n))
 if ex=='ALL':
  bank=np.load(bg/'fixed_draw_identity.npz');assert np.array_equal(ix,bank['indices']) and np.array_equal(sel,bank['sid'].astype(str))
 result=[];diags=[];balances=[];weights=[];drawlog=[]
 def add(model,est,valid,accepted=True,reason='',ess=(None,None)):
  base=80 if model=='original80_unweighted' else 74
  count=len(ids) if base==80 else n
  active=ex=='ALL' or base!=count
  for j,key in enumerate(wet.WATER+(['weight_composition'] if model in models else [])):
   kind='net' if j==3 else 'out'
   comp=[('adjusted_difference' if model in models else 'difference'),'humidity','relative_motion',('adjusted_difference' if model in models else 'difference'),'class_weight_composition'][j]
   val,lo,hi=est[j] if active and accepted else [np.nan]*3
   rr=ref.loc[(model,kind,comp)]
   if ex=='ALL':
    assert int(rr.valid_draws)==valid
    np.testing.assert_allclose([val,lo,hi],rr[['estimate','ci_low','ci_high']].to_numpy(float),rtol=0,atol=1e-10)
   result.append(dict(domain='water',metric=key,excluded_basin=ex,adjustment=model,estimate=val,ci_lower=lo,ci_upper=hi,unit='10^12 kg',direction='temporary minus final departure',n_sid=count,n_events=count,n_pairs=count,n_bin_pairs=None,original_sid=base,original_events=base,original_pairs=base,removed_sid=base-count,ess_decay=ess[0] if active else None,ess_temporary=ess[1] if active else None,attempts=2000 if active else 0,valid_draws=valid,failed_draws=2000-valid if active else 0,status=('ok' if accepted else 'not_reportable') if active else 'not_applicable',reason=reason if active else 'absent from this support',interval=('conditional on valid refits' if valid<2000 else 'SID percentile 95%') if active and accepted else '',width=hi-lo,baseline=rr.estimate,shift=val-rr.estimate,absolute_change=abs(val-rr.estimate),baseline_width=rr.ci_high-rr.ci_low))
 for model,ss in [('original80_unweighted',ids),('supported74_unweighted',sel)]:
  active=ex=='ALL' or len(ss)<(80 if ss is ids else 74)
  v=raw.loc[ss]
  out=raw_water(v) if active and ss is ids else {k:wet.bootstrap_summary(v[k].values/1e12,ix) for k in wet.WATER} if active else {}
  add(model,[[out[k][f] for f in ['estimate','low','high']] for k in out],2000 if active else 0,ess=[len(ss)]*2)
  if active:weights.append(e[e.sid.isin(ss)][['sid','event_id','event_class','basin_genesis','t0']].assign(weight=1/len(ss),adjustment=model))
 for model in models:
  if ex!='ALL' and n==74:
   add(model,[],0);continue
  X,names=event_design(sub,state=model==models[1]);y=sub.event_class.eq('internal').to_numpy(int)
  if ex=='ALL':
   frozen=wet.read(bg/(model+'_weights_design.csv'));assert frozen.event_id.tolist()==sub.event_id.tolist()
   np.testing.assert_allclose(X,frozen[names].values,atol=1e-13,rtol=1e-14)
  def data(kind):return flux[flux.kind==kind].set_index('sid').loc[sel,['temporary','final','difference','humidity','relative_motion']].to_numpy(float)/1e12
  out,net=data('out'),data('net')
  np.testing.assert_allclose(raw.loc[sel,wet.WATER].values/1e12,np.c_[out[:,2:5],net[:,2]],atol=1e-13)
  def fit(m):
   f=wet.fit_logit(X,y,m);wt=np.where(y==1,1-f['prob'],f['prob'])*m
   reason='nonconvergence' if not f['success'] else 'no_overlap_mass' if min(wt[:n].sum(),wt[n:].sum())<=1e-9 else ''
   if reason:return f,wt,np.full(5,np.nan),reason
   a=wet.components(wt,n,out);b=wet.components(wt,n,net)
   assert abs(a[0]-sum(a[1:4]))<1e-11
   return f,wt,np.r_[a[:3],b[0],a[3]],''
  f,wt,pt,reason=fit(np.ones(2*n));norm=np.r_[wt[:n]/wt[:n].sum(),wt[n:]/wt[n:].sum()]
  if ex=='ALL':np.testing.assert_allclose(norm,frozen.class_normalized_weight,atol=1e-12,rtol=1e-10)
  ess=[1/(v@v) for v in np.split(norm,2)]
  bal=wet.balance(X,y,wt,names);mx=bal.smd.abs().max()
  balances.append(bal.assign(adjustment=model))
  if not reason:reason='ESS below 10' if min(ess)<10 else 'max absolute SMD above 0.1' if mx>.1 else ''
  weights.append(sub[['sid','event_id','event_class','basin_genesis','t0']].assign(weight=norm,adjustment=model,propensity=f['prob']))
  boot=[]
  for j,ii in enumerate(ix):
   fj,_,v,why=fit(np.tile(np.bincount(ii,minlength=n),2));boot.append(v)
   drawlog.append(dict(adjustment=model,draw=j,rank=fj['rank'],iterations=fj['iterations'],max_abs_eta=fj['max_abs_eta'],reason=why,valid=not why))
  ok=np.isfinite(boot).all(1);valid=int(ok.sum());assert valid
  est=np.c_[pt,np.nanquantile(boot,[.025,.975],axis=0).T]
  add(model,est,valid,not reason,reason,ess)
  diags.append(dict(adjustment=model,n_sid=n,ess_decay=ess[0],ess_temporary=ess[1],max_abs_smd=mx,rank=f['rank'],columns=len(names),design='|'.join(names),reference=sorted(sub.basin_genesis.unique())[0],max_weight=max(norm),point_accepted=not reason,reason=reason,valid_draws=valid,failed_draws=2000-valid,nonconvergence=sum(t['reason']=='nonconvergence' for t in drawlog if t['adjustment']==model),rank_deficient_draws=sum(t['rank']<len(names) for t in drawlog if t['adjustment']==model)))
 write(pd.DataFrame(result),p/'contrasts.csv')
 for k,t in [('balance',balances),('weights',weights),('adjustment_diagnostics',diags),('draw_status',drawlog)]:
  if t:write((pd.concat(t) if isinstance(t[0],pd.DataFrame) else pd.DataFrame(t)).assign(excluded_basin=ex,domain='water'),p/(k+'.csv'))
 save(dict(inputs=hashes,outputs={f.name:sha(f) for f in p.glob('*.csv')},seconds=time.time()-start),cp)
 print(ex,len(ids),n,diags,flush=True)
if __name__=='__main__':
 wp_ids=sorted(ev.loc[ev.basin_genesis.eq('WP'),'sid'].unique())
 assert len(wp_ids)==22
 contrast=raw_water(raw.loc[wp_ids])
 write(pd.DataFrame([dict(metric=k,n_sid=22,estimate=v['estimate'],ci_lower=v['low'],ci_upper=v['high']) for k,v in contrast.items() if k in wet.WATER[:3]]),root/'within_wp.csv')
 basins=['ALL','EP','NA','NI','SA','SI','SP','WP']
 for ex in basins:run(ex)
 for k in ['contrasts','weights','membership','adjustment_diagnostics','balance','draw_status']:
  df=pd.concat([wet.read(root/ex/(k+'.csv')) for ex in basins if (root/ex/(k+'.csv')).exists()])
  write(df,root/(k+'.csv'))
  if k=='contrasts':write(df.drop_duplicates(['excluded_basin','adjustment']).drop(columns=['metric','estimate','ci_lower','ci_upper','width','baseline','baseline_width','shift','absolute_change']),root/'support.csv')
 assert all(sha(x)==hashes[x.name] for x in inputs)

