"""Production paired transport, overlap weighting and SID resampling routines."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

DATA = Path(__file__).resolve().parent / "inputs"
WATER = ["gross_outward_difference", "outward_humidity_contribution",
         "outward_relative_motion_contribution", "net_inward_difference"]


def read(path):
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


def bootstrap_summary(values, indices):
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 1 and indices.shape[1] == len(v)
    if not np.isfinite(v).all():
        return {'n': len(v), 'finite_n': int(np.isfinite(v).sum()), 'estimate': None,
                'low': None, 'high': None, 'status': 'NA conditional quantity undefined; no draw replacement'}
    boot = v[indices].mean(axis=1)
    return {'n': len(v), 'finite_n': len(v), 'estimate': float(v.mean()),
            'low': float(np.quantile(boot, .025)), 'high': float(np.quantile(boot, .975)),
            'status': 'COMPUTED'}


def water_results(events):
    values = read(DATA / "water_values_kg.csv").set_index("sid").sort_index()
    draw_rule = json.loads((DATA / "resampling.json").read_text(encoding="utf8"))
    water = events[events.water_original_member]
    assert water.sid.is_unique and set(values.index)==set(water.sid)
    results = []
    for sample,ids in [("original",water.sid),("restricted",water.loc[water.water_retained,"sid"])]:
        v = values.loc[sorted(ids)]
        rng = np.random.default_rng()
        rng.bit_generator.state = draw_rule["water_original_bank_initial_state"]
        ix = rng.integers(0, len(v), (draw_rule["draws"],len(v)))
        if sample=="original":
            assert hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()==draw_rule["water_original_bank_little_endian_int64_sha256"]
        for col in WATER:
            s = bootstrap_summary(v[col].to_numpy()/1e12, ix)
            assert s["status"]=="COMPUTED"
            results.append(dict(metric=col, unit="10^12 kg", sample=sample, estimate=s["estimate"], ci_low=s["low"],
                                ci_high=s["high"], n_sid=len(v), n_return_events=len(v), n_units=len(v), valid_draws=len(ix)))
    return results


def fit_logit(X,y,m=None,ridge=0.,penalty_mask=None):
    """IRLS with scaled SVD basis; optional fixed RMS-scale slope ridge."""
    if m is None:m=np.ones(len(y))
    pos=m>0; XX=X[pos];yy=y[pos];ww=m[pos]
    scale=np.sqrt(np.average(XX*XX,axis=0,weights=ww));scale=np.where(scale>0,scale,1.)
    if penalty_mask is None:penalty_mask=np.ones(X.shape[1])
    Z=XX/scale;weighted_Z=np.sqrt(ww)[:,None]*Z
    augmented_Z=np.vstack([weighted_Z,np.sqrt(ridge)*np.diag(np.sqrt(penalty_mask))]) if ridge else weighted_Z
    u,s,vt=np.linalg.svd(augmented_Z,full_matrices=False)
    rank=int((s>np.finfo(float).eps*max(augmented_Z.shape)*s[0]).sum());V=vt[:rank].T;D=Z@V;beta=np.zeros(rank)
    P=V.T@(np.asarray(penalty_mask)[:,None]*V)
    def loss(b):
        z=D@b;return np.sum(ww*(np.logaddexp(0,z)-yy*z))+.5*ridge*(b@P@b)
    success=False
    for it in range(100):
        pr=expit(D@beta);g=D.T@(ww*(pr-yy))+ridge*P@beta;H=D.T@((ww*pr*(1-pr))[:,None]*D)+ridge*P
        step=np.linalg.lstsq(H,g,rcond=None)[0];a=1.;old=loss(beta)
        while a>2**-25 and loss(beta-a*step)>old+1e-12:a*=.5
        nb=beta-a*step
        if np.max(np.abs(D@(nb-beta)))<1e-8 and np.max(np.abs(g))/ww.sum()<1e-9:
            beta=nb;success=True;break
        beta=nb
        if ridge==0 and np.max(np.abs(D@beta))>40:break
    coef=(V@beta)/scale;pred=expit(X@coef)
    return dict(success=success,coef=coef,prob=pred,rank=rank,columns=X.shape[1],iterations=it+1,
                max_abs_eta=float(np.max(np.abs(X@coef))),gradient=float(np.max(np.abs(g))/ww.sum()),ridge_alpha=ridge)


def balance(X,y,w,names):
    rows=[]
    for j,n in enumerate(names):
        if n=='intercept':continue
        a=X[y==1,j];b=X[y==0,j];den=np.sqrt((np.var(a)+np.var(b))/2)
        m1=np.average(a,weights=w[y==1]);m0=np.average(b,weights=w[y==0])
        wa=w[y==1];wb=w[y==0];va=np.average((a-m1)**2,weights=wa);vb=np.average((b-m0)**2,weights=wb)
        grid=np.unique(np.r_[a,b]);cdfa=np.array([wa[a<=t].sum()/wa.sum() for t in grid]);cdfb=np.array([wb[b<=t].sum()/wb.sum() for t in grid])
        rows.append(dict(covariate=n,mean_internal=float(m1),mean_final=float(m0),difference=float(m1-m0),smd=float((m1-m0)/den) if den else 0.,variance_ratio=float(va/vb) if vb else np.nan,weighted_KS=float(np.max(np.abs(cdfa-cdfb)))))
    return pd.DataFrame(rows)


def components(w, n, x):
  wd=w[:n]/w[:n].sum();wt=w[n:]/w[n:].sum();wp=(wt+wd)/2
  return np.array([wt@x[:,0]-wd@x[:,1],wp@x[:,3],wp@x[:,4],.5*(wt-wd)@(x[:,0]+x[:,1]),wp@x[:,2]])
