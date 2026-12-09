from common import *
def ess(x):return x.sum()**2/x.pow(2).sum()
df=pd.read_csv(DATA/'unit_weights.csv',keep_default_na=False,float_precision='round_trip')
cells=[]
for (support,kind,model,k),x in df.groupby(['support','unit_type','model','side'],sort=False):
  x=x.copy();x['w']=x.unit_weight;assert np.isclose(x.w.sum(),1)
  x['all']='all'
  for key in ['all','genesis_basin','actual_basin','month','hemisphere']:
   for level,z in x.groupby(key,dropna=False):
    cells.append(dict(support=support,unit_type=kind,model=model,side=k,dimension=key,level=level,n_sid=z.sid.nunique(),n_events=z.event_id.nunique() if kind not in ('eligible','index') else 0,n_pairs=(len(z) if kind=='pair' else 0),n_matches=(len(z) if kind=='match' else 0),n_units=len(z),unit_share=len(z)/len(x),weight_share=z.w.sum(),unit_ESS=ess(z.w),sid_ESS=ess(z.groupby('sid').w.sum()),different_from_genesis_units=((z.actual_basin!=z.genesis_basin)&(z.actual_basin!='unknown')).sum(),unknown_basin_units=(z.actual_basin=='unknown').sum()))

comp=pd.DataFrame(cells)
comp.loc[comp.unit_type.isin(['eligible','index']),'n_events']=np.nan
comp.loc[comp.unit_type!='pair','n_pairs']=np.nan
comp.loc[comp.unit_type!='match','n_matches']=np.nan
comp.to_csv(OUT/'sample_composition.csv',index=False)
