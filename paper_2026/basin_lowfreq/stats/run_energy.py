from common import *
import time,zipfile,argparse,scipy,pyarrow
ROOT=OUT/'energy'
ROOT.mkdir(exist_ok=True)
os.chdir(ROOT)
R=DATA/'energy'
archive=R/'reference.zip'
files=[Path(__file__),HERE/'common.py',HERE/'_adjusted_legacy_helpers.py',HERE/'report_energy.py']+sorted(p for p in R.iterdir() if p.name!='bootstrap_fit_status.csv')
import _adjusted_legacy_helpers as h
assert h.SEED==650117 and h.REPS==2000
basins=['EP','NA','NI','SI','SP','WP']
targets=['raw_all_original_matches','raw_same_supported_background','background_adjusted']
def sha(p):
 with open(p,'rb') as f:
  g=hashlib.sha256()
  for b in iter(lambda:f.read(2**20),b''):g.update(b)
  return g.hexdigest()
def write(p,x):
 p=Path(p);t=p.with_name(p.name+'.tmp')
 if isinstance(x,pd.DataFrame):x.to_csv(t,index=False,encoding='utf-8-sig')
 elif isinstance(x,str):t.write_text(x,encoding='utf-8')
 else:t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v)),encoding='utf-8')
 t.replace(p)
def fingerprint():
 return dict(files={p.name:sha(p) for p in files},python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,pyarrow=pyarrow.__version__,seed=h.SEED,reps=h.REPS)
def load(drop):
 p=pd.read_parquet(R/'matched_covariates.parquet')
 assert p.pair_id.is_unique and p.groupby('sid').basin_genesis.nunique().eq(1).all() and sorted(p.basin_genesis.unique())==basins
 p=p.loc[p.basin_genesis.ne(drop)].reset_index(drop=True)
 v=pd.read_parquet(R/'request_values.parquet')
 # Keep all original outcomes for common eligibility. Fit only the requested 16-day slow window.
 vs=[v[(v.slow_boundary_days==d)&(v.window==w)&(v.metric==m)].set_index('request_id').value for d in (8,16,32) for w in (0,1) for m in ('APE','C_A_to_K')]
 y0,y1=[np.stack([s.reindex(p[k+'_request_id']).to_numpy() for s in vs],axis=1) for k in ('decay','rise')]
 names=[x[7:] for x in p if x.startswith('decay__')]
 A,C=[p[[k+'__'+n for n in names]].to_numpy(float) for k in ('decay','rise')]
 ok=np.isfinite(np.column_stack([A,C,y0,y1])).all(axis=1)
 assert np.isfinite(np.column_stack([y0[:,4:6],y1[:,4:6]])).all()
 args=tuple(x[ok] for x in [p.sid.to_numpy(str),p.event_id.to_numpy(str),p.basin_genesis.to_numpy(str),A,C,y0[:,4:6],y1[:,4:6]])
 return p,names,A,C,y0[:,4:6],y1[:,4:6],ok,args
def point(drop):
 p,names,A,C,u,v,ok,args=load(drop)
 d=h.adaptive(*args,{z:1 for z in np.unique(args[0])})
 return p,names,A,C,u,v,ok,args,d
def run(drop):
 sub=ROOT/drop;sub.mkdir(exist_ok=True)
 sig=sha('inputs.json');check=sub/'draws.npz'
 p,names,A,C,u,v,ok,args,d=point(drop)
 write(sub/'point.json',d)
 raw=[h.raw_calc(p.sid.to_numpy(str),p.event_id.to_numpy(str),u[:,i],v[:,i]) for i in range(2)]
 rawdraw=np.column_stack([r[1] for r in raw])
 write(sub/'raw.json',[r[0] for r in raw])
 ids=np.unique(args[0]);ix=np.random.default_rng(h.SEED).integers(0,len(ids),size=(h.REPS,len(ids)))
 draws=np.full((h.REPS,2,2),np.nan);log=[]
 if check.exists():
  with np.load(check) as f:
   assert str(f['sig'])==sig and np.array_equal(f['ix'],ix) and np.array_equal(f['raw'],rawdraw)
   draws[:]=f['draws'];log=json.loads(str(f['log']))
 if drop=='ALL' and not log:
  # Reuse the original 2,000 refits and verify every published endpoint plus point support.
  with np.load(R/'BOOTSTRAP_DRAWS.npz') as z:
   for i,j in enumerate((4,5)):
    np.testing.assert_allclose(rawdraw[:,i],z['raw_all_'+str(j)],atol=1e-17,rtol=2e-13)
    for k,t in enumerate(targets[1:]):draws[:,k,i]=z[t+'_'+str(j)]
  log=json.loads(pd.read_csv(R/'bootstrap_fit_status.csv',keep_default_na=False).to_json(orient='records'))
  assert len(log)==h.REPS
 def save():
  t=sub/'draws.tmp'
  with t.open('wb') as f:np.savez_compressed(f,sig=sig,raw=rawdraw,draws=draws,ix=ix,sid=ids,log=json.dumps(log,default=lambda v:v.tolist()))
  t.replace(check)
  write(sub/'CHECKPOINT.json',dict(excluded=drop,completed=len(log),requested=h.REPS,input_sha=sig,sha256=sha(check),failed=int(np.isnan(draws[:len(log),1,0]).sum())))
  print(drop,len(log),time.strftime('%H:%M:%S'),flush=True)
 for i in range(len(log),h.REPS):
  try:
   result=h.adaptive(*args,dict(zip(ids,np.bincount(ix[i],minlength=len(ids)))))
   if 'raw_same_support' in result:draws[i,0]=result['raw_same_support']
   if result['success']:draws[i,1]=result['estimate']
   log.append(dict(draw=i,**{k:result.get(k) for k in ['success','reason','logit_status','n_sid_support','n_events_support','n_bin_pairs_support','iterations','rank','supported_basins','unsupported_basins']}))
  except Exception as exc:
   if isinstance(exc,AssertionError):raise
   log.append(dict(draw=i,success=False,reason=f'{type(exc).__name__}: {exc}'))
  if len(log)%100==0:save()
 save()
 if drop=='ALL':
  with zipfile.ZipFile(archive) as z:ref=pd.read_csv(z.open('native/ENERGY_ADJ.csv'),float_precision='round_trip',keep_default_na=False,na_values=[''])
  checks=[]
  for i,j in enumerate((4,5)):
   for k,t in enumerate(targets):
    r=ref[(ref.job_id.astype(str)==str(j))&(ref.target==t)].iloc[0]
    est=raw[i][0] if k==0 else h.summarize(d[['raw_same_support','estimate'][k-1]][i],draws[:,k-1,i])
    for col in ('estimate','lower','upper','valid_bootstrap','failed_bootstrap'):
     np.testing.assert_allclose(est[col],float(r[col]),atol=1e-17,rtol=2e-13)
     checks.append(dict(record_id=r.record_id,field=col,archive=r[col],recovered=est[col],error=est[col]-float(r[col])))
  base=pd.read_csv(R/'matched_support.csv',keep_default_na=False)
  assert np.array_equal(base.pair_id,p.pair_id) and np.array_equal(base.background_complete,ok)
  assert np.array_equal(np.flatnonzero(base.conditional_support),np.flatnonzero(ok)[d['original_indices']])
  write(sub/'baseline_check.csv',pd.DataFrame(checks))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['baseline','basin','verify'],required=True);parser.add_argument('--jobs',type=int,default=2);arg=parser.parse_args()
 files.append(R/'bootstrap_fit_status.csv')
 fp=fingerprint()
 if Path('inputs.json').exists():assert json.loads(Path('inputs.json').read_text())==fp
 else:write('inputs.json',fp)
 if arg.stage!='verify':run('ALL')
 if arg.stage=='basin':
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(arg.jobs) as pool:list(pool.map(run,basins))
 if arg.stage!='baseline':
  from report_energy import report
  report()
 assert fp==fingerprint()

