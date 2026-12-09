from common import *
import _adjusted_legacy_helpers as est
D=OUT/'spatial';D.mkdir(exist_ok=True)
def csv(p):return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')
def table(p,t):t.to_csv(p,index=False)
df=csv(DATA/'energy/energy_wind_bin_pairs.csv')
rows=[]
def region_means(v,j):
 dd=v['radius_km'][j];tc=v['MWT_Tprime'][j];w=v['MWT_omega'][j];tr=v['MWR_Tprime_K'][j]
 c=float(v['c']);gas=float(v['gas_constant']);area=v['area_m2']
 np.testing.assert_allclose(dd,dist(float(v['center_lat'][j]),float(v['center_lon'][j]),v['latitude'],v['longitude']),atol=1e-8)
 assert np.array_equal(v['mask_t'][dd<=800],v['mask_omega'][dd<=800])
 entry={}
 for code,lo,hi in [('inner',0,300),('outer',300,800)]+[(f'r{i}',i,i+100) for i in range(0,800,100)]:
  region=(dd>=lo)&(dd<=hi);assert region.any()
  for what,x in [('APE',.5*c*tc**2),('C_A_to_K',-gas/70000*tc*w),('T',tr),('RMS',tr**2)]:
   ok=region&np.isfinite(x);frac=area[ok].sum()/area[region].sum()
   m=np.average(x[ok],weights=area[ok]) if frac>=.8 else np.nan
   entry[code+'_'+what]=float(np.sqrt(m) if what=='RMS' else m)
   if what in ['APE','C_A_to_K']:
    entry[code+'_'+what+'_fraction']=frac;entry[code+'_'+what+'_cells']=ok.sum()
  entry[code+'_grid_cells']=region.sum()
 return entry
def dist(lat,lon,y,x):
 b,l=np.radians(lat),np.radians(lon);u,v=np.radians(y),np.radians(x)
 return 12742*np.arcsin(np.sqrt(np.clip(np.sin((u-b)/2)**2+np.cos(b)*np.cos(u)*np.sin((v-l)/2)**2,0,1)))

for s,sub in df.groupby('sid'):
 with np.load(DATA/'fields'/(s+'.npz'),allow_pickle=False) as f:
  v={k:f[k] for k in f.files}
 for u in sub.itertuples():
  for side in ('rise','decay'):
   q=getattr(u,side+'_request_id');j=v['request_id'].tolist().index(q)
   assert pd.Timestamp(str(v['UTC'][j]))==pd.Timestamp(u.UTC_rise if side=='rise' else u.UTC_Resolution)
   item=region_means(v,j)
   for k in ('APE','C_A_to_K'):np.testing.assert_allclose(item['inner_'+k],getattr(u,side+'_'+k),atol=1e-12,rtol=1e-11)
   rows.append(dict(sid=s,pair_id=u.pair_id,event_id=u.event_id,wind_bin=u.wind_bin,side=side,request_id=q,original_weight=u.baseline_weight,t_omega_mask_equal=True,**item))
sup=pd.DataFrame(rows)
assert len(sup)==330 and sup.request_id.nunique()==323
metrics=['APE','C_A_to_K','T','RMS']
ok=np.isfinite(sup[[z+'_'+k for z in ('inner','outer') for k in metrics]]).all(axis=1)&sup.t_omega_mask_equal
sup['record_valid']=ok;sup['common']=ok.groupby(sup.pair_id).transform('all')
sup['reason']=np.where(sup.common,'kept',np.where(ok,'opposite side unsupported','region lacks valid area or unequal masks'))
sup['common_weight']=0.
for side,z in sup.loc[sup.common].groupby('side'):
 sup.loc[z.index,'common_weight']=est.equal_weights(z.sid,z.event_id)/z.sid.nunique()
 assert np.isclose(sup.loc[z.index,'common_weight'].sum(),1.)
sup['native_file']='inputs/fields/'+sup.sid+'.npz'
table(D/'lowfreq_spatial_support.csv',sup)
out=[];temp=[];radial=[];side= sup.set_index(['side','pair_id'])
def stats(frame,v,zone,metric,kind,limits=True):
 a=frame.copy();a['rise']=v[0];a['decay']=v[1]
 assert np.isfinite(a[['rise','decay']]).all().all()
 by=a.groupby(['sid','event_id'])[['rise','decay']].mean().groupby('sid').mean().sort_index()
 ix=np.random.default_rng(est.SEED).integers(0,len(by),size=(est.REPS,len(by)))
 vv=by.to_numpy();draw=vv[ix].mean(axis=1);pt=vv.mean(axis=0)
 if metric=='pooled_RMS':draw=np.sqrt(draw);pt=np.sqrt(pt)
 item=dict(scope=kind,region=zone,metric=metric,unit={'APE':'J kg-1','C_A_to_K':'W kg-1'}.get(metric,'K'),n_sid=len(by),n_events=a.event_id.nunique(),n_pairs=len(a))
 for name,p,b in [('rise',pt[0],draw[:,0]),('decay',pt[1],draw[:,1]),('difference',pt[0]-pt[1],draw[:,0]-draw[:,1])]:
  item[name]=p
  if limits:item[name+'_lo'],item[name+'_hi']=np.quantile(b,[.025,.975])
 if metric in ['APE','C_A_to_K']:
  ref,boots=est.raw_calc(a.sid,a.event_id,a.decay,a.rise)
  np.testing.assert_allclose(draw[:,0]-draw[:,1],boots,atol=2e-14)
  np.testing.assert_allclose([item['difference'],item['difference_lo'],item['difference_hi']],[ref['estimate'],ref['lower'],ref['upper']],rtol=1e-11,atol=1e-14)
  out.append(item)
 else:temp.append(item)
for k in metrics[:2]:stats(df,[df['rise_'+k],df['decay_'+k]],'0–300',k,'A_original')
keep=df.loc[df.pair_id.isin(sup.loc[sup.common,'pair_id'])].copy()
def pair(zone,k):return np.array([side.loc[t].loc[keep.pair_id,zone+'_'+k].to_numpy() for t in ('rise','decay')])
for k in metrics:
 inside=pair('inner',k);outside=pair('outer',k)
 for t,z,v in [('B_common','0–300',inside),('C_common','300–800',outside),('D_paired','inner minus outer',inside-outside)]:stats(keep,v,z,k,t)
# RMS above averages record-specific area RMS by original hierarchy. Also provide root of weighted mean square.
for zone in ('inner','outer'):stats(keep,pair(zone,'RMS')**2,zone,'pooled_RMS','common')
for lo in range(0,800,100):
 zone='r'+str(lo);band=f'{lo}–{lo+100}'
 good=np.isfinite(pair(zone,'T')).all(axis=0)
 for k in ['T','RMS']:stats(keep.loc[good],pair(zone,k)[:,good],band,k,'radial_descriptive',False)
 radial.append(dict(region=band,n_excluded=int((~good).sum()),excluded_pair_ids=';'.join(keep.loc[~good,'pair_id'])))
table(D/'radial_support.csv',pd.DataFrame(radial))
table(D/'lowfreq_spatial_contrasts.csv',pd.DataFrame(out));table(D/'lowfreq_temperature_structure.csv',pd.DataFrame(temp))
for name,data in [('lowfreq_spatial_contrasts',out),('lowfreq_temperature_structure',temp)]:
 check=pd.read_csv(D/(name+'.csv'),float_precision='round_trip');pd.testing.assert_frame_equal(check,pd.DataFrame(data),check_exact=True)
assert len(csv(D/'lowfreq_spatial_support.csv'))==2*len(df)
