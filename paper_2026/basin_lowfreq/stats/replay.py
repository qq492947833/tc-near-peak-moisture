"""Reproduce the archived statistics from the released derived inputs."""
from common import *
import argparse,subprocess,platform,importlib.metadata as meta

def read(f):
 return pd.read_csv(f,keep_default_na=False,na_values=[''],float_precision='round_trip',low_memory=False)
def compare(label,a,b,keys,columns=None):
 assert not a.duplicated(keys).any() and not b.duplicated(keys).any(),label
 a,b=[x.set_index(keys).sort_index() for x in (a,b)]
 pd.testing.assert_index_equal(a.index,b.index)
 columns=b.columns if columns is None else columns
 worst=0.;exact=True
 for k in columns:
  av,bv=a[k],b[k]
  if av.dtype.kind in 'if' and bv.dtype.kind in 'if':
   aa,bb=av.astype(float).values,bv.astype(float).values
   np.testing.assert_allclose(aa,bb,rtol=2e-11,atol=2e-13,equal_nan=True,err_msg=label+' '+k)
   delta=abs(aa-bb)
   if np.isfinite(delta).any():worst=max(worst,float(np.nanmax(delta)))
   exact &= np.array_equal(aa,bb,equal_nan=True)
  else:pd.testing.assert_series_equal(av,bv,check_dtype=False,check_exact=True)
 return dict(rows=len(a),columns=len(columns),max_abs_numeric_error=worst,all_equal=bool(exact))

def verify(folder,inputs):
 expected=inputs/'expected'
 log={}
 for dom in ['water','energy']:
  for file,keys in [('contrasts',['excluded_basin','adjustment','metric']),('weights',['excluded_basin','pair_id'] if dom=='energy' else ['excluded_basin','adjustment','event_id']),('adjustment_diagnostics',['excluded_basin']+(['adjustment'] if dom=='water' else []))]:
   k=dom+'_'+file
   log[k]=compare(k,read(folder/dom/(file+'.csv')),read(expected/(k+'.csv')),keys)
 wp=read(folder/'water/within_wp.csv')
 log['within_wp']=compare('within_wp',wp,read(expected/'within_wp.csv'),['metric'],['estimate','ci_lower','ci_upper','n_sid'])
 assert wp.n_sid.eq(22).all()
 np.testing.assert_allclose(wp.estimate.iloc[0],wp.estimate.iloc[1:].sum(),atol=1e-13)
 for table in ['lowfreq_spatial_contrasts','lowfreq_temperature_structure','lowfreq_spatial_support']:
  a,b=read(folder/'spatial'/(table+'.csv')),read(expected/(table+'.csv'))
  if table.endswith('_support'):
   keys=['pair_id','side'];cols=[k for k in a if k not in keys+['native_file']]
   assert a.common.all() and (a.sid.nunique(),a.event_id.nunique(),a.pair_id.nunique())==(108,115,165)
  else:keys=['scope','region','metric'];cols=None
  log[table]=compare(table,a,b,keys,cols)
 keys=['support','model','side','dimension','level']
 log['composition']=compare('composition',read(folder/'sample_composition.csv'),read(expected/'sample_composition.csv'),keys)
 return log

if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--out',type=Path,default=OUT)
 ap.add_argument('--inputs',type=Path,default=DATA)
 ap.add_argument('--jobs',type=int,default=2)
 ap.add_argument('--verify-only',action='store_true')
 args=ap.parse_args()
 folder=args.out.resolve();inputs=args.inputs.resolve()
 folder.mkdir(exist_ok=True,parents=True)
 assert __debug__ and args.jobs>0
 os.environ.update(BASIN_OUTPUT=str(folder),BASIN_INPUTS=str(inputs),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
 for line in (inputs/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
  digest,path=line.split('  ',1)
  assert sha(inputs/path)==digest,path
 if not args.verify_only:
  for cmd in [['composition.py'],['spatial.py'],['water.py'],['run_energy.py','--stage','basin','--jobs',str(args.jobs)]]:
   subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/cmd[0]),*cmd[1:]],cwd=folder,check=True)
 results=verify(folder,inputs)
 receipt=dict(verified=True,checks=results,python=platform.python_version(),versions={m:meta.version(m) for m in ('numpy','scipy','pandas','pyarrow')},code={p.name:sha(p) for p in HERE.glob('*.py')},input_manifest=sha(inputs/'SHA256SUMS.txt'))
 (folder/'verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
 print(json.dumps(results,indent=2))
