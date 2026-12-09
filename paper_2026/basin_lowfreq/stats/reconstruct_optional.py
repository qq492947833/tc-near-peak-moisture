"""Fixed-grid low-frequency diagnostic. Optional upstream reconstruction."""
from pathlib import Path
import os,sys
from common import *
D=OUT/'reconstruction';D.mkdir(exist_ok=True)
import numpy as np,pandas as pd,h5py,json,hashlib,time,traceback,platform,importlib.util
# Supply the original production directory and 700 hPa ERA5 temperature file.
M=Path(sys.argv[1]).resolve();A=M/'addendum_20261023'
T=Path(sys.argv[2]).resolve()
F=DATA/'energy/energy_wind_bin_pairs.csv'
REQ=A/'source_data/rise_unique_point_requests.csv'
OP=M/'cache/mwt_operator_N1024_j5_8_symmetric_physical.npy'
MW=M/'source_package/MWT.py';READ=M/'scripts/read_era5_fixed_block.py'

P=D/'fields';P.mkdir(exist_ok=True)
def load(f):
 sp=importlib.util.spec_from_file_location(f.stem,f);v=importlib.util.module_from_spec(sp);sp.loader.exec_module(v);return v
def sha(f):
 h=hashlib.sha256()
 with open(f,'rb') as x:
  for b in iter(lambda:x.read(2**20),b''):h.update(b)
 return h.hexdigest()
def stamp(f):return [str(f),f.stat().st_size,f.stat().st_mtime_ns]
def key(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def write(f,x):
 t=f.with_suffix('.part');t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');os.replace(t,f)
def csv(f):return pd.read_csv(f,float_precision='round_trip',keep_default_na=False)
def table(f,x):
 t=f.with_suffix('.part');x.to_csv(t,index=False);os.replace(t,f)
def dist(lat,lon,y,x):
 b,l=np.radians(lat),np.radians(lon);u,v=np.radians(y),np.radians(x)
 return 12742*np.arcsin(np.sqrt(np.clip(np.sin((u-b)/2)**2+np.cos(b)*np.cos(u)*np.sin((v-l)/2)**2,0,1)))
def val(x):return np.asarray(x).item()
def check(x,msg):
 if not x:raise ValueError(msg)
def build(s,sub,h,op,rec,req):
 pl=json.loads(h.attrs['plan_json']);assert (pl['N'],pl['raw_N'],pl['j0'],pl['j1'],pl['dt_seconds'])==(1024,1088,5,8,21600)
 assert h.attrs['MWT_operator_sha256']==sha(OP)
 y,x=[h['coordinates/'+k][:] for k in ('latitude','longitude')]
 assert np.all(np.diff(y)==.25) and np.allclose(np.diff(x),.25,rtol=0,atol=1e-10)
 ti=h['coordinates/selected_union_indices'][:];ts=h['coordinates/selected_UTC_seconds'][:]
 assert np.array_equal(ts,pd.Timestamp(pl['raw_start_UTC']).timestamp()+ti*21600)
 ip=int(np.flatnonzero(h['coordinates/pressure_Pa'][:]==70000)[0]);iw=int(np.flatnonzero(h['coordinates/omega_pressure_Pa'][:]==70000)[0])
 c=float(h['basic_state/c'][ip]);gas=float(h['basic_state/gas_constant'][()]);tb=float(h['reference/temperature_mean'][ip]);assert tb==h['basic_state/temperature_mean'][ip]
 old=M/'cache'/s/'diagnostics.h5'
 if old.exists():
  with h5py.File(old,'r') as o:
   np.testing.assert_array_equal(h['basic_state/c'][:],o['basic_state/c'][:]);np.testing.assert_array_equal(h['reference/temperature_mean'][:],o['reference/temperature_mean'][:])
 mask=h['support/fixed_1088_pressure_grid'][ip];mo=h['support/fixed_1088_omega_grid'][iw]
 ids=sorted(set(sub.rise_request_id)|set(sub.decay_request_id));records=[];union=np.zeros_like(mask)
 for q in ids:
  z=req.loc[q];assert z.sid==s and z.actual_track_point and z.position_available and not z.position_extrapolated
  tt=int(pd.Timestamp(z.UTC).timestamp());k=int(np.flatnonzero(ts==tt)[0]);assert tt-21600 in ts and tt+21600 in ts
  dd=dist(z.lat,z.lon,y[:,None],x[None,:]);inside=dd<=800
  iy,ix=np.where(inside);pad=int(min(iy.min(),ix.min(),len(y)-1-iy.max(),len(x)-1-ix.max()))
  assert pad>=1 and 0<=ti[k]<1024,(q,pad,k)
  union|=inside;records.append((q,z,k,pad))
 iy,ix=np.where(union);sy=slice(iy.min(),iy.max()+1);sx=slice(ix.min(),ix.max()+1)
 raw=load(READ).read_era5_fixed_block(T,'t',pl['raw_start_UTC'],1024,(y[sy][0],y[sy][-1]),(x[sx][0]-1e-8,x[sx][-1]+1e-8),float(x.mean()))
 np.testing.assert_array_equal(raw['latitude'],y[sy]);np.testing.assert_allclose(raw['longitude'],x[sx],rtol=0,atol=1e-10);assert raw['units']=='K'
 anom=raw['field'][:,iy-iy.min(),ix-ix.min()]-tb;del raw
 valid=mask[iy,ix];assert np.isfinite(anom[:,valid]).all()
 indices=[ti[k] for q,z,k,pad in records]
 recon=rec[indices]@anom;calc=op[indices]@anom
 direct=load(MW).MWT(anom[:,valid][:,:2],j0=5,j1=8,return_reconstruction=True)
 np.testing.assert_allclose(recon[:,valid][:,:2],direct[1][0,indices],rtol=1e-10,atol=1e-10)
 payload=dict(latitude=y[iy],longitude=x[ix],request_id=ids,temperature_reference_K=tb,c=c,mask_t=valid,mask_omega=mo[iy,ix],time_index=indices,gas_constant=gas)
 area=6371000.**2*np.deg2rad(.25)*np.diff(np.sin(np.deg2rad(np.stack((y[iy]-.125,y[iy]+.125)))),axis=0)[0]
 payload['area_m2']=area
 rows=[];snap=[]
 for j,(q,z,k,pad) in enumerate(records):
  tc=h['coefficients/main/t'][0,k,ip,sy,sx][iy-iy.min(),ix-ix.min()];w=h['coefficients/main/omega'][0,k,iw,sy,sx][iy-iy.min(),ix-ix.min()]
  np.testing.assert_array_equal(np.isfinite(tc),valid);np.testing.assert_array_equal(np.isfinite(w),mo[iy,ix])
  np.testing.assert_allclose(tc[valid],calc[j,valid],atol=1e-10,rtol=1e-10)
  tr=np.where(valid,recon[j],np.nan);dd=dist(z.lat,z.lon,y[iy],x[ix]);snap.append(np.stack([dd,tc,w,tr]))
  entry=dict(sid=s,request_id=q,UTC=z.UTC,center_lat=z.lat,center_lon=z.lon,Tbar_K=tb,c=c,raw_start=pl['raw_start_UTC'],time_index=int(ti[k]),grid_pad_cells=pad,full_disc=True,main_6h_steps=1024,fixed_mask_steps=1088,t_omega_mask_equal=bool(np.array_equal(valid[dd<=800],mo[iy,ix][dd<=800])),max_coeff_error=float(np.max(abs(tc[valid]-calc[j,valid]))),reference='legacy_verified' if old.exists() else 'original_increment')
  for code,lo,hi in [('inner',0,300),('outer',300,800)]+[(f'r{i}',i,i+100) for i in range(0,800,100)]:
   region=(dd>=lo)&(dd<=hi);assert region.any()
   for what,v in [('APE',.5*c*tc**2),('C_A_to_K',-gas/70000*tc*w),('T',tr),('RMS',tr**2)]:
    ok=region&np.isfinite(v);frac=area[ok].sum()/area[region].sum()
    m=np.average(v[ok],weights=area[ok]) if frac>=.8 else np.nan
    entry[code+'_'+what]=float(np.sqrt(m) if what=='RMS' else m)
    if what in ['APE','C_A_to_K']:
     entry[code+'_'+what+'_fraction']=frac;entry[code+'_'+what+'_cells']=ok.sum()
   entry[code+'_grid_cells']=region.sum()
  rows.append(entry)
 payload.update(zip(['radius_km','MWT_Tprime','MWT_omega','MWR_Tprime_K'],np.moveaxis(np.array(snap),1,0)))
 payload.update(center_lat=[z.lat for q,z,k,pad in records],center_lon=[z.lon for q,z,k,pad in records],UTC=[z.UTC for q,z,k,pad in records])
 tab=pd.DataFrame(rows).set_index('request_id')
 for side in ['rise','decay']:
  for k in ['APE','C_A_to_K']:np.testing.assert_allclose(tab.loc[sub[side+'_request_id'],'inner_'+k],sub[side+'_'+k],atol=1e-12,rtol=1e-11)
 dest=P/(s+'.npz');tmp=P/(s+'.part.npz');np.savez_compressed(tmp,**payload)
 with np.load(tmp) as test:
  for k,v in payload.items():np.testing.assert_array_equal(test[k],v)
 os.replace(tmp,dest);table(P/(s+'.csv'),pd.DataFrame(rows))

df=csv(F);req=pd.read_csv(REQ,float_precision='round_trip').set_index('request_id',verify_integrity=True)
op=np.load(OP)[0];co,rec=load(MW).MWT(np.eye(1024),j0=5,j1=8,return_reconstruction=True)
np.testing.assert_allclose(op,co[0],atol=1e-13);rec=rec[0];del co
for s,sub in df.groupby('sid'):
 with h5py.File(A/'cache'/s/'increment.h5','r') as h:build(s,sub,h,op,rec,req)
 with np.load(P/(s+'.npz')) as got,np.load(DATA/'fields'/(s+'.npz')) as expected:
  for k in expected.files:
   if got[k].dtype.kind=='f':np.testing.assert_allclose(got[k],expected[k],atol=1e-11,rtol=1e-11,equal_nan=True)
   else:np.testing.assert_array_equal(got[k],expected[k])
