"""Read back checkpointed energy results and verify all published baseline fields."""
from run_energy import *
def csv(p):return pd.read_csv(p,keep_default_na=False,na_values=[''],float_precision='round_trip')
def counts(g):return dict(n_sid=g.sid.nunique(),n_events=g[['sid','event_id']].drop_duplicates().shape[0],n_bin_pairs=len(g))
def report():
 rows=[];wt=[];bal=[];diag=[];supp=[];boots=[];snap={};n0={};base_b={};refs={}
 with zipfile.ZipFile(archive) as z:pub=csv(z.open('native/ENERGY_ADJ.csv'))
 for drop in ['ALL']+basins:
  folder=Path(drop)
  cp=json.loads((folder/'CHECKPOINT.json').read_text())
  assert cp['completed']==h.REPS and cp['input_sha']==sha('inputs.json') and cp['sha256']==sha(folder/'draws.npz')
  p,names,A,C,u,v,ok,args,d=point(drop)
  if drop=='ALL':p0=p
  pd.testing.assert_frame_equal(p,p0[p0.basin_genesis!=drop].reset_index(drop=True))
  assert drop not in p.basin_genesis.values
  good=np.zeros(len(p),bool)
  good[np.flatnonzero(ok)[d.get('original_indices',np.array([],int))]]=True
  with np.load(folder/'draws.npz') as f:
   assert f['sig']==sha('inputs.json')
   draws=f['draws']; rd=f['raw'];log=pd.DataFrame(json.loads(str(f['log'])))
   ids=np.unique(args[0]);np.testing.assert_array_equal(ids,f['sid'])
   np.testing.assert_array_equal(np.random.default_rng(h.SEED).integers(0,len(ids),size=(h.REPS,len(ids))),f['ix'])
  assert len(log)==h.REPS and np.array_equal(log.success,np.isfinite(draws[:,1,0]))
  log.insert(0,'excluded_basin',drop);boots.append(log)
  rawstats=json.loads((folder/'raw.json').read_text())
  t=p[['sid','event_id','pair_id','wind_bin','basin_genesis','rise_request_id','decay_request_id','UTC_rise','UTC_Resolution','wind_rise','wind_Resolution']].copy()
  t.insert(0,'excluded_basin',drop)
  t['complete']=ok;t['supported']=good
  for k,x in enumerate(['APE','C_A_to_K']):
   t['decay_'+x]=u[:,k];t['rise_'+x]=v[:,k]
  t['p_decay']=np.nan;t['p_rise']=np.nan
  if 'p0' in d:
   t.loc[ok,'p_decay']=d['p0'];t.loc[ok,'p_rise']=d['p1']
  t['support_reason']=np.select([~ok,good,~(t.p_decay.between(.1,.9)&t.p_rise.between(.1,.9)),t.basin_genesis.isin(d.get('unsupported_basins',[]))],['incomplete','retained','phase_probability','no_within_basin_hull_intersection'],default=d.get('reason','unknown'))
  assert t.support_reason.ne('').all()
  ess={}
  for label,mask in [('raw',np.ones(len(p),bool)),('complete',ok),('common',good)]:
   g=p[mask];w=h.equal_weights(g.sid.to_numpy(),g.event_id.to_numpy());w=w/w.sum()
   if label=='common':np.testing.assert_allclose(w,d['pair_weights']/np.sum(d['pair_weights']))
   t[label+'_weight']=0.;t.loc[mask,label+'_weight']=w
   sw=pd.Series(w).groupby(g.sid.to_numpy()).sum()
   np.testing.assert_allclose(sw,1/len(sw))
   assert np.isclose(w.sum(),1)
   ess[label]=(1/(sw@sw),1/(w@w))
   ma,mc,smd=h.balance(A[mask],C[mask],w)
   for name,x,y,z in zip(names,ma,mc,smd):
    bal.append(dict(excluded_basin=drop,support=label,covariate=name,decay_mean=x,rise_mean=y,SMD_rise_minus_decay=z))
   for bn,bg in t[mask].groupby('basin_genesis'):
    supp.append(dict(excluded_basin=drop,support=label,retained_basin=bn,**counts(bg),weight_share=bg[label+'_weight'].sum(),weight_max_bin=bg[label+'_weight'].max()))
  # Effective signed outcome coefficients of the WLS phase contrast are distinct from design weights.
  X=np.column_stack([np.r_[np.zeros(good.sum()),np.ones(good.sum())],np.vstack([A[good],C[good]])])
  w=d['pair_weights'];w=np.r_[w,w]/2
  scale=np.linalg.norm(np.sqrt(w)[:,None]*X,axis=0);scale=np.where(scale>0,scale,1.)
  Z=np.sqrt(w)[:,None]*(X/scale)
  coeff=np.linalg.lstsq(Z,np.diag(np.sqrt(w)),rcond=None)[0][0]/scale[0]
  assert np.isclose(coeff[:good.sum()].sum(),-1) and np.isclose(coeff[good.sum():].sum(),1)
  np.testing.assert_allclose(coeff@np.vstack([u[good],v[good]]),d['estimate'],rtol=1e-10,atol=1e-16)
  for phase,x in zip(('decay','rise'),np.split(coeff,2)):
   t['phase_contrast_coef_'+phase]=0.;t.loc[good,'phase_contrast_coef_'+phase]=x
  wt.append(t)
  diag.append(dict(excluded_basin=drop,fit_design='|'.join(['phase']+names),design_columns=X.shape[1],rank=d.get('rank'),zero_columns='|'.join(np.array(['phase']+names)[~X.any(axis=0)]),logit_rank=np.linalg.matrix_rank(np.vstack([A[ok],C[ok]])),unsupported_basins='|'.join(d['unsupported_basins']),phase_logit=d['logit_status'],max_abs_SMD=max(abs(r['SMD_rise_minus_decay']) for r in bal if r['excluded_basin']==drop and r['support']=='common' and np.isfinite(r['SMD_rise_minus_decay'])),successful=int(log.success.sum()),failed=int((~log.success).sum()),failure_reasons=json.dumps(log.loc[~log.success,'reason'].value_counts().to_dict()),n_incomplete=int((~ok).sum()),n_outside_probability=int((t.support_reason=='phase_probability').sum()),n_excluded_hull=int((t.support_reason=='no_within_basin_hull_intersection').sum()),wind_mismatch_kt=np.average((p.wind_rise-p.wind_Resolution)[good],weights=t.common_weight[good]),**counts(p[good])))
  for k,adj in enumerate(['raw','common_raw','background_adjusted']):
   s='raw' if k==0 else 'common'; g=p if k==0 else p[good]
   if drop=='ALL':n0[k]=counts(g);base_b[k]=set(g.basin_genesis);snap[k]=set(g.pair_id)
   for i,(metric,unit,m) in enumerate([('APE','J kg^-1',1.),('C_A_to_K','10^-4 W kg^-1',1e4)]):
    vals=rd[:,i] if k==0 else draws[:,k-1,i]
    z=rawstats[i]['estimate'] if k==0 else d[['raw_same_support','estimate'][k-1]][i]
    a=h.summarize(z,vals)
    if drop=='ALL':
     r=pub[(pub.job_id.astype(str)==str(4+i))&(pub.target==targets[k])].iloc[0]
     for key,value in counts(g).items():assert int(r[key])==value
     refs[k,i]=r.record_id,z
    ref,bz=refs[k,i];valid=(drop=='ALL' or drop in base_b[k])
    change=z-bz
    remain=set(p0.loc[p0.basin_genesis.ne(drop),'pair_id'])&snap[k]
    row=dict(domain='energy',metric=metric,excluded_basin=drop,adjustment=adj,unit=unit,direction='reintensification minus decay',pressure_hpa=700,region='0–300 km',window='>16 d',support=s,baseline_id=ref,**{'original_'+x:v0 for x,v0 in n0[k].items()},**counts(g),directly_removed_bins=len(snap[k])-len(remain),newly_supported_bins=len(set(g.pair_id)-remain),lost_additional_bins=len(remain-set(g.pair_id)),sid_ess=ess[s][0],bin_ess=ess[s][1],requested=2000,valid_bootstrap=a['valid_bootstrap'],failed_bootstrap=a['failed_bootstrap'],seed=650117,ci_method='SID percentile, 95%; adaptive support refit for common and adjusted',status='reportable' if valid else 'not_applicable',reason='' if valid else 'No original point support in this basin; refit logged for eligibility only')
    for key,value in [('estimate',z),('ci_lower',a['lower']),('ci_upper',a['upper']),('ci_width',a['upper']-a['lower']),('change',change),('absolute_change',abs(change))]:
     row[key]=m*value if valid else np.nan
     row[key+'_SI']=value if valid else np.nan
    rows.append(row)
 for item in rows[:6]:
  row={key:val if key in ['domain','metric','adjustment','unit','direction','pressure_hpa','region','window','support','baseline_id'] or key.startswith('original_') else np.nan for key,val in item.items()}
  row.update(excluded_basin='SA',status='not_applicable',reason='No original matched units; no deletion performed');rows.append(row)
 outputs={'contrasts':pd.DataFrame(rows),'support':pd.DataFrame(supp),'adjustment_diagnostics':pd.DataFrame(diag),'weights':pd.concat(wt),'balance':pd.DataFrame(bal),'fit_status':pd.concat(boots)}
 for name,df in outputs.items():
  path=name+'.csv';write(path,df)
  assert csv(path).shape==df.shape
 for name in ['original_matched_background_complete','conditional_support']:
  expected=csv(R/'covariate_balance.csv').query('population==@name').set_index('covariate')
  selected='complete' if name.startswith('original') else 'common'
  obs=outputs['balance'].query("excluded_basin=='ALL' and support==@selected").set_index('covariate')
  for c in ['decay_mean','rise_mean','SMD_rise_minus_decay']:
   np.testing.assert_allclose(obs.loc[expected.index,c],expected[c],rtol=1e-10,atol=1e-12)
 write('CHECKPOINT.json',dict(status='VERIFIED',sha256={str(p):sha(p) for p in [Path(__file__),Path('inputs.json'),Path('ALL/baseline_check.csv')]+[Path(x+'.csv') for x in outputs]+[Path(x)/'draws.npz' for x in ['ALL']+basins]}))
 write('REQUIREMENT_STATUS.json',dict(baseline='verified points, support, raw draws and endpoints; archived adaptive draws reused',deletions=basins,unrepresented='SA; NI excluded from original conditional support',readback='verified'))

