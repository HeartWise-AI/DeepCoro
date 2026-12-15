import glob, sys, json, numpy as np, pandas as pd
OUT={}
from sklearn.metrics import roc_auc_score
S="/volume/DeepCoro/experiments/step3"
def parts(a): return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{S}/integrated_v21_{a}_run1/epoch_00_val/parts/*_predictions.parquet"))])
P={"v19.2":pd.read_parquet(f"{S}/integrated_v19_occluded_v16e2_run1/epoch_02_val/val_predictions.parquet"),"CTL e0":parts("CTL"),"NEW e0":parts("NEW")}
for k,v in P.items():
    if "StudyInstanceUID" in v.columns: v=v.set_index("StudyInstanceUID")
    P[k]=v[~v.index.duplicated()]
lab=pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v16/val_studies.parquet")
lab=lab[~lab.uid.str.contains("::")].set_index("uid")
segs=[c[:-9] for c in lab.columns if c.endswith("_stenosis") and c!="lvp_stenosis"]
rng=np.random.default_rng(0)
def metr(p,u):
    au=[];rs=[]
    for g in segs:
        y=lab.loc[u,f"{g}_stenosis"].astype(float).to_numpy(); s=p.loc[u,f"{g}_sev"].to_numpy(); m=~np.isnan(y)
        if (y[m]>=70).sum()>=10 and (y[m]<70).sum()>=10: au.append(roc_auc_score(y[m]>=70,s[m]))
        rs.append(np.corrcoef(s[m],y[m])[0,1])
    return np.mean(au),np.mean(rs)
for title,keys in [("v19.2 vs control (studies the control has finished)",["v19.2","CTL e0"]),("all three (studies the new model has finished)",["v19.2","CTL e0","NEW e0"])]:
    u=set(lab.index)
    for k in keys: u&=set(P[k].index)
    u=np.array(sorted(u)); base={k:metr(P[k],u) for k in keys}
    print(f"\n{title}: n={len(u)} studies")
    B=[]
    for b in range(200):
        ub=u[rng.integers(0,len(u),len(u))]; B.append({k:metr(P[k],ub) for k in keys})
    for k in keys:
        line=f"  {k}: macro AUROC {base[k][0]:.3f}, mean segment r {base[k][1]:.3f}"
        if k!="v19.2":
            d=np.array([[x[k][i]-x["v19.2"][i] for i in (0,1)] for x in B])
            lo,hi=np.percentile(d,[2.5,97.5],0)
            OUT.setdefault(title,{"n":int(len(u))})[k]={"auroc":[base[k][0]-base["v19.2"][0],lo[0],hi[0]],"r":[base[k][1]-base["v19.2"][1],lo[1],hi[1]]}
            line+=f"  | vs v19.2: AUROC {base[k][0]-base['v19.2'][0]:+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}], r {base[k][1]-base['v19.2'][1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]"
        print(line)

json.dump(OUT,open("results/prelim_partial_val.json","w"),indent=1)
