"""Append or verify the basin and low-frequency tables in Supplementary Data 1."""
from pathlib import Path
import argparse, csv, hashlib, io, math, re, zipfile
from lxml import etree as E

BOOK='Supplementary_Data_1.xlsx'
PACK='Supplementary_Data_1_CSV.zip'
PREFIX='basin_lowfreq/'
NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
P='http://schemas.openxmlformats.org/package/2006/relationships'
T='http://schemas.openxmlformats.org/package/2006/content-types'
TITLES=['Basin influence','Lowfreq spatial contrasts','Basin-lowfreq support']
NOTES=[
 ['Basin influence on paired moisture and wind-matched energy contrasts',
  'ALL uses the original sample. Each deletion removes entire cyclones by genesis basin. BI-WP01–03 describe the 22 western North Pacific pairs alone.',
  'Read status before comparing rows. A blank estimate can denote an inapplicable deletion. Intervals use 2,000 cyclone draws. The WP deletion with storm-state adjustment uses 1,999 valid refits.',
  'Water is temporary minus final departure. Adjusted export includes a class-weight composition term. Energy is recovery minus decay. CI widths and changes retain the units of each estimate.'],
 ['Wind-matched spatial contrasts at 700 hPa in the >16 d window',
  'Recovery minus decay, with 108 cyclones, 115 events and 165 matched wind-bin pairs. Regions are in km. Conversion is in W kg⁻¹ here. Multiply by 10,000 for Supplementary Fig. 11.',
  'D_paired is inner minus outer using the same cyclone draws. T denotes the signed reconstructed temperature anomaly. RMS averages record-level area-weighted root mean squares. pooled_RMS takes the square root last.',
  'The 100 km bands are descriptive. Their interval cells are intentionally blank. APE and conversion use transform coefficients. The figure map gives the source row and plotted field.'],
 ['Support, sample composition and diagnostics',
  'Filter section for record type. NA denotes the North Atlantic. Monthly cyclone counts can overlap. Weights are normalised within each sample, model and side.',
  'Energy has 2,000 archived baseline fits and 12,000 deletion fits. The NI deletion contributes 2,000 eligibility checks outside the original conditional support. Five adjusted deletions are informative.',
  'Blank cells outside a record type are inapplicable. See the basin_lowfreq directory of the CSV package for event identities, weights, fit status, spatial coverage, methods and the entry index.']]
def q(n):return '{'+NS+'}'+n
def sha(b):return hashlib.sha256(b).hexdigest()
def letter(i):
 s=''
 while i:i,a=divmod(i-1,26);s=chr(65+a)+s
 return s
def xml(e):return E.tostring(e,encoding='utf-8',xml_declaration=True,standalone=True)
def rows(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def matrix(data):
 out=[]
 for names in [('basin_influence',),('lowfreq_spatial_contrasts','lowfreq_temperature_structure'),('support',)]:
  ds=sum([rows(data[k+'.csv']) for k in names],[])
  keys=list(dict.fromkeys(k for d in ds for k in d))
  out.append([keys]+[[d.get(k,'') for k in keys] for d in ds])
 return out
def sheet(notes,table):
 s=E.Element(q('worksheet'),nsmap={None:NS});h=len(notes)+2
 end=letter(len(table[0]));last=len(table)+h-1
 E.SubElement(s,q('dimension'),ref=f'A1:{end}{last}')
 v=E.SubElement(E.SubElement(s,q('sheetViews')),q('sheetView'),workbookViewId='0',showGridLines='1')
 E.SubElement(v,q('pane'),xSplit='2',ySplit=str(h),topLeftCell=f'C{h+1}',activePane='bottomRight',state='frozen')
 E.SubElement(v,q('selection'),pane='bottomRight',activeCell=f'C{h+1}',sqref=f'C{h+1}')
 cols=E.SubElement(s,q('cols'));width=[]
 for i,key in enumerate(table[0],1):
  n=max([len(key)]+[len(r[i-1]) for r in table[1:]])
  size=max(17,min(53,n+4));width.append(size)
  E.SubElement(cols,q('col'),min=str(i),max=str(i),width=str(size),customWidth='1')
 sd=E.SubElement(s,q('sheetData'))
 for i,vals in enumerate([[x] for x in notes]+[[]]+table,1):
  lines=max([1]+[math.ceil(len(x)/(0.72*width[j])) for j,x in enumerate(vals) if x])
  height=(27 if i==1 else 44 if i<h-1 else 7 if i<h else min(390,17*lines+5))
  r=E.SubElement(sd,q('row'),r=str(i),ht=str(height),customHeight='1')
  for j,x in enumerate(vals,1):
   if not x:continue
   c=E.SubElement(r,q('c'),r=letter(j)+str(i),s='4' if i==1 else '98' if i==h else '99')
   if i>h and re.fullmatch(r'[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?',x):
    E.SubElement(c,q('v')).text=x
   else:
    c.set('t','inlineStr');E.SubElement(E.SubElement(c,q('is')),q('t')).text=x
 E.SubElement(s,q('autoFilter'),ref=f'A{h}:{end}{last}')
 mc=E.SubElement(s,q('mergeCells'),count=str(len(notes)))
 for i in range(1,len(notes)+1):E.SubElement(mc,q('mergeCell'),ref=f'A{i}:G{i}')
 return xml(s)
def build(old,out,folder):
 data={p.relative_to(folder).as_posix():p.read_bytes() for p in sorted(folder.rglob('*')) if p.is_file()}
 data['SHA256SUMS.txt']=''.join(sha(b)+'  '+k+'\n' for k,b in data.items() if k!='SHA256SUMS.txt').encode()
 assert old.resolve()!=out.resolve()
 out.mkdir(parents=True,exist_ok=True)
 def put(dst,n,b):dst.writestr(zipfile.ZipInfo(n,(2000,1,1,0,0,0)),b,compress_type=zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(old/PACK) as z,zipfile.ZipFile(out/PACK,'w') as dst:
  assert not any(k.startswith(PREFIX) for k in z.namelist())
  for m in z.infolist():dst.writestr(m,z.read(m))
  for k,b in data.items():put(dst,PREFIX+k,b)
 with zipfile.ZipFile(old/BOOK) as z,zipfile.ZipFile(out/BOOK,'w') as dst:
  parts=['xl/workbook.xml','xl/_rels/workbook.xml.rels','[Content_Types].xml']
  bk,rels,types=[E.fromstring(z.read(k)) for k in parts]
  sheets=bk.find(q('sheets'));assert len(sheets)==30
  new={}
  for n,(name,notes,table) in enumerate(zip(TITLES,NOTES,matrix(data)),31):
   k=f'xl/worksheets/sheet{n}.xml';assert k not in z.namelist()
   rid=f'rBasinLow{n}'
   E.SubElement(sheets,q('sheet'),name=name,sheetId=str(n)).set('{'+R+'}id',rid)
   E.SubElement(rels,'{'+P+'}Relationship',Id=rid,Type=R+'/worksheet',Target='/'+k)
   E.SubElement(types,'{'+T+'}Override',PartName='/'+k,ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
   new[k]=sheet(notes,table)
  changed=dict(zip(parts,map(xml,[bk,rels,types])))
  for m in z.infolist():dst.writestr(m,changed.get(m.filename,z.read(m)))
  for k,b in new.items():put(dst,k,b)
def verify(old,out):
 with zipfile.ZipFile(old/PACK) as z,zipfile.ZipFile(out/PACK) as a:
  assert a.testzip() is None and len(set(a.namelist()))==len(a.namelist())
  assert a.namelist()[:len(z.namelist())]==z.namelist()
  for k in z.namelist():assert z.read(k)==a.read(k),k
  data={k[len(PREFIX):]:a.read(k) for k in a.namelist()[len(z.namelist()):] if k.startswith(PREFIX)}
  assert len(data)+len(z.namelist())==len(a.namelist())
  print('Original CSV members preserved',len(z.namelist()),'added',len(data))
  sums=dict(line.split('  ',1)[::-1] for line in data['SHA256SUMS.txt'].decode().splitlines())
  assert sums=={k:sha(b) for k,b in data.items() if k!='SHA256SUMS.txt'}
  approved={
    "basin_influence.csv": "b297c8da5a075ac78466d7f95309d97980d76dc3bc8822f3f56ff72c90e57452",
    "detail/adjustment_diagnostics.csv": "e8070b3645445406f44b3b56869973cdd708c387c112f99e45af9e43bc7b47d6",
    "detail/baseline_reproduction.csv": "e6902da86d04f32d05336f5d5ec73ac50384fec3d25dd0b05addd1d530872f26",
    "detail/composition/archived_balance.csv": "11de94cc91e9691d398f5248ca7e3761e43642a69ac21a0bca0b354689d5809c",
    "detail/composition/concentration.csv": "bf708b79379d6a96717444f438cba73224a2bd279e62d4c58671a546d15480c6",
    "detail/composition/environment_trajectory_audit.csv": "86e39206e73bb6cf9c48f53f08edc7e959aa060cbbf61b3cb643d217815a7f04",
    "detail/composition/environment_trajectory_composition.csv": "385ad6925abcf110972ee5e386b4697172f85b222cc49830367ed6768787e94c",
    "detail/composition/existing_pressure_region_shift_checks.csv": "0293ecc4f3c159d7a9d7ba8f9e22debe1025d4c8a8e896cb8bf8e339a4a919fa",
    "detail/composition/existing_time_window_checks.csv": "d5b32dcf64d8a70eb0914f445d70a60aa388e420cedd566589f902b115c8b644",
    "detail/composition/genesis_counts.csv": "c85101a5cf4dbc746050f9b765b761a5ecd05ecf11c5762b9a795775b6300305",
    "detail/composition/lowfreq_cache_metadata.csv": "826472d8e98e036af2eb80151b448c340570e656c2bc4bb63d447d12d1091909",
    "detail/composition/matched_records.csv": "5d2de53d395c0a5b6963d7226b7ba203901cba8f5251889bd1643df8834e2cd6",
    "detail/composition/pair_shifts.csv": "ce125c8a1adbeb89a639938bd11524117c9150fc46f757adf0bc8377bfea7b5d",
    "detail/composition/unit_weights.csv": "a569882497878af52531755dbba67dfaac7c6e273ccfc56c88d251b9ddd2e46b",
    "detail/energy/adjustment_diagnostics.csv": "50536ea1cbd7d1fb5e88d9881872acc06997fd9d4451e91e5c274cefa3306e59",
    "detail/energy/balance.csv": "12cb688b49c8e42980b9ee0bad1c1fc5b1aa632807211a2232e671298be7a179",
    "detail/energy/contrasts.csv": "8a6efb7d3f4262dd64a7c26284339557cc3c92b4d831269ec117da4ab3009460",
    "detail/energy/exclusions.csv": "8718ffd74f8e9044af1dd522e62c59828c4d4045fa243ac4354bc436fb9eabe3",
    "detail/energy/fit_status.csv": "f959f2a2577ac0829ae5c1747fff45c8f7639a4d7f338e1d6304300e1bf5145f",
    "detail/energy/support.csv": "7729d6db1360f741e0f2f9da59d287d1ba0bb0b12e0b4070cec2f006bbc3dfd3",
    "detail/energy/weights.csv": "cd2904dbf13ba6c7a01ca1ad924030784bdef7280fc3eef3342a1f208d31933e",
    "detail/leave_one_basin_out_contrasts.csv": "a51f0a9e87c65338ef8500f590556486efd257c280559df2c0f9bf6d0348ed7a",
    "detail/leave_one_basin_out_support.csv": "dc45c7e852cc1f49483400edaa4398f6b1608cfab050b5648dec8040e5bcfe83",
    "detail/lowfreq/radial_support.csv": "907fd7f12c726be4a87c7bbac3a4910576fba8e63a3be6e22842e49914b9f0f0",
    "detail/lowfreq_spatial_contrasts.csv": "b6258ce514e812614bd92dca8b65b2ed566d4c03305f8166cf727bb39c0e1984",
    "detail/lowfreq_spatial_support.csv": "da9835c2890864141107a02e905e1e02f466de2a652991bc0b92a0a87c89f7c2",
    "detail/lowfreq_temperature_structure.csv": "0a6fbc4cd6d6a90a8af9a7ad65b4eb05a1ad09b119c83d486b87175bb43df07c",
    "detail/paired_basin_month_audit.csv": "d80691a103a5aa4f9210725ead56c5fd0965b968d35054481c1c7fd039fd4b93",
    "detail/retained_basin_weights.csv": "269d0e1c778d35a87f38b212a7bbae9d64f2790bb51431e176534245e79cd6cc",
    "detail/sample_composition.csv": "974c62ab523acec557a525ed5f07d0fdadb4a8e6ef7a834c3f74aca29e802ff6",
    "detail/water/adjustment_diagnostics.csv": "75b5fdac5bc11d26d8a56fff350c8b1a24fcc7204a7669065eba4e62180f1faa",
    "detail/water/balance.csv": "e923ae124cd32f9bacaf489da90999658644f71ba93db65fb8b6d1bb933b37b4",
    "detail/water/baseline_check.csv": "b3a6cd619066273c8702e2cd7b20225a731b49ceef3967a982f3bdd1670ce01b",
    "detail/water/contrasts.csv": "1b1213265295a39bed6d79e3340cf226e87faa6368f9dc9130cc1daafcefbb01",
    "detail/water/draw_status.csv": "c8e8a90bff302e5089ffa870a695cf658edc2e318643d9546c86496d1c5098dd",
    "detail/water/membership.csv": "c16f2a2cf1ed24795bfcc95cb5e608d3818d066032c1a66b611b53877bf30247",
    "detail/water/support.csv": "aa39a6ce31a01b6e2ff63a3710e9dd2839c483a0088751cc1cf0cbf568f5903c",
    "detail/water/weights.csv": "b7788c93491a2b59275777bf597d5bfa705201f57fb4703ccf01e8ad4709f3e9",
    "detail/water_resampling.json": "12aeff41b11458925014b2eac12f6a37a3efbf3a30fd3b045d7cd43ddb8328cf",
    "detail/within_wp_sid.csv": "a6d6750c2f17d0a82f611aebf683f59585144fd1c0d01e8c68b9990fdd6cd98b",
    "entry_index.csv": "8f7f3019d08b12c4250e7394f478fe7672edf626fae71adc074ae5144a7b6b33",
    "figure_data_map.csv": "33a0102efe50d48a02dc1f992a33ee4a136c7876b4a5b3ef894c8c66d6f709ce",
    "lowfreq_spatial_contrasts.csv": "909d3b6e9da6a34411dd9c82ad38651a9ace9d4c45623e5e8ab9b90f9f4b7a4f",
    "lowfreq_temperature_structure.csv": "98a52ed4628d991858702023a448f527ada92fe8b7995bcd69d84d92731a2661",
    "README.md": "36fdcec9094fbe808dba030e3d27db2e54f4518814f62cd108ffe0a337191cea",
    "support.csv": "6a7b7270fc50bbac1be34b4f057d34338a2c75f7c24d1e0592334fe8235e60b0",
    "SHA256SUMS.txt": "8718fb327bf3804f3a3ffb61d53c80b619919bcb5f06e23245027d584590cb2a"
}
  assert {k:sha(b) for k,b in data.items()}==approved, "Members differ from the verified v2.1.8 archive"
  ix=rows(data['entry_index.csv']);ids=[r[0] for m in matrix(data) for r in m[1:]]
  assert ids==[r['entry_id'] for r in ix] and len(ids)==len(set(ids))
  mp=rows(data['figure_data_map.csv']);assert {r['panel'] for r in mp}==set('abcd') and {r['entry_id'] for r in mp}<=set(ids)
  assert len(mp)==19
  for r in mp:
   z=rows(data[r['source_file']])[int(r['csv_row'])-2]
   assert all(z[k]==r[k] for k in ('entry_id','scope','metric','region','n_sid','n_events','n_pairs'))
   assert z['unit']==r['source_unit']
   f=r['source_field']
   for a,b in [(f,'estimate'),(f+'_lo','ci_lower'),(f+'_hi','ci_upper')]:
    if not z[a]:assert r[b]=='' and r['panel']=='d'
    else:assert float(z[a])==float(r[b])
  for k in ['lowfreq_spatial_contrasts.csv','lowfreq_temperature_structure.csv']:
   oldrows=rows(data['detail/'+k]);newrows=rows(data[k])
   assert len(oldrows)==len(newrows)
   for x,y in zip(oldrows,newrows):assert all(x[k]==y[k] for k in x)
  bi=rows(data['basin_influence.csv']);prev=rows(data['detail/leave_one_basin_out_contrasts.csv'])
  assert len(bi)==len(prev)+3
  for x,y in zip(prev,bi):
   for k in ('domain','metric','excluded_basin','adjustment','status','unit','estimate','ci_lower','ci_upper'):
    assert x[k]==y[k]
   if x['status']=='reportable':
    for k in ['n_sid','n_events','n_pairs','n_bin_pairs','valid_bootstrap','failed_bootstrap']:assert x[k]==y[k]
   else:assert not x['estimate'] and x['status']=='not_applicable'
  wp=rows(data['detail/within_wp_sid.csv']);assert len(wp)==len(set(x['sid'] for x in wp))==22
  assert abs(sum(float(x['weight']) for x in wp)-1)<1e-14
  for x in wp:assert math.isclose(float(x['gross_outward_difference']),float(x['outward_humidity_contribution'])+float(x['outward_relative_motion_contribution']),abs_tol=2e-14)
  for z in bi[-3:]:
   assert math.isclose(float(z['estimate']),math.fsum(float(x[z['metric']]) for x in wp)/22,abs_tol=2e-14)
   assert math.isclose(float(z['global_mean']),(22*float(z['estimate'])+58*float(z['leave_WP_out_mean']))/80,abs_tol=2e-14)
  fx=rows(data['detail/energy/fit_status.csv']);assert len(fx)==14000
  for ex in ['ALL','EP','NA','NI','SI','SP','WP']:
   group=[x for x in fx if x['excluded_basin']==ex]
   assert len(group)==2000 and all(x['success']=='True' for x in group)
  matrix_ids={row[0]:(title,n) for title,m in zip(TITLES,matrix(data)) for n,row in enumerate(m[1:],7)}
  for r in ix:assert matrix_ids[r['entry_id']]==(r['worksheet'],int(r['excel_row']))
 with zipfile.ZipFile(old/BOOK) as z,zipfile.ZipFile(out/BOOK) as a:
  assert a.testzip() is None
  for k in z.namelist():
   if k not in ['xl/workbook.xml','xl/_rels/workbook.xml.rels','[Content_Types].xml']:assert z.read(k)==a.read(k),k
  names=lambda f:[n.get('name') for n in E.fromstring(f.read('xl/workbook.xml')).find(q('sheets'))]
  assert names(a)==names(z)+TITLES
  for n,(notes,tab) in enumerate(zip(NOTES,matrix(data)),31):
   root=E.fromstring(a.read(f'xl/worksheets/sheet{n}.xml'))
   actual={c.get('r'):''.join(c.itertext()) for c in root.iter(q('c'))}
   for i,vs in enumerate(tab,len(notes)+2):
    for j,v in enumerate(vs,1):assert actual.get(letter(j)+str(i),'')==v,(n,i,j)
   print(TITLES[n-31],len(tab)-1,'data rows verified against CSV')
 print('All 30 original worksheet parts preserved. Entry IDs verified',len(ids))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('previous',type=Path);ap.add_argument('release',type=Path)
 ap.add_argument('--append',type=Path,help='Rebuild into a separate directory using the extracted basin_lowfreq directory')
 a=ap.parse_args()
 if a.append:build(a.previous,a.release,a.append)
 verify(a.previous,a.release)

