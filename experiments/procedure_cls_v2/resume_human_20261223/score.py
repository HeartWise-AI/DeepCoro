"""Held-out scoring by prereg.md. Aggregates only -> result.json"""
import json, numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
X=pd.read_parquet("private/table.parquet"); X["g"]=X.pt.fillna(X.study); K=["phase3","main_structure","contrast_t","stent_soft","imaging","old_stent"]
def load(arm,folds):
    z=[np.load(f"private/pred/{arm}_{f}.npz") for f in folds]; ix=np.concatenate([a["ix"] for a in z]); o=np.argsort(ix); return ix[o],{k:np.concatenate([a[k] for a in z])[o] for k in K}
P={"BASE":load("BASE",[0]),"CTL":load("CTL",[0]),"NEW":load("NEW",range(5))}; ix=P["BASE"][0]
for a in P: assert (P[a][0]==ix).all(), a
D=X.iloc[ix].reset_index(drop=True); rng=np.random.default_rng(0); R={}
def boot(f,m,n=2000):
    s=np.where(m)[0]; g=D.g.values[s]; u=np.unique(g); by={k:s[g==k] for k in u}; b=[]
    for _ in range(n):
        try: b.append(f(np.concatenate([by[k] for k in rng.choice(u,len(u))])))
        except ValueError: pass
    b=np.array(b,float); return [round(float(f(s)),4),*[round(float(v),4) for v in np.nanpercentile(b,[2.5,97.5])]]
y=D.phase3.values; ph=(D.origin=="phase").values&(y>=0)
acc={a:(P[a][1]["phase3"].argmax(1)==y).astype(float) for a in P}
for nm,m in {"all":ph,"labelled before Dec 18 noon":ph&~D.late.values.astype(bool),"labelled after":ph&D.late.values.astype(bool)}.items():
    R["phase accuracy, "+nm]={"n":int(m.sum()),**{a:boot(lambda i:acc[a][i].mean(),m) for a in P},**{f"{a}-CTL":boot(lambda i:(acc[a][i]-acc["CTL"][i]).mean(),m) for a in("NEW",)}}
dd=ph&np.isin(y,[0,1])
def au(i,t,s):
    if len(set(t[i]))<2: raise ValueError
    return roc_auc_score(t[i],s[i])
R["device AUROC"]={"n":int(dd.sum()),**{a:boot(lambda i:au(i,y==1,P[a][1]["phase3"][:,1]),dd) for a in P}}
st=(D.origin=="phase").values&(D.main_structure.values>=0); R["structure accuracy"]={"n":int(st.sum()),**{a:boot(lambda i:(P[a][1]["main_structure"].argmax(1)==D.main_structure.values)[i].mean(),st) for a in P}}
os_=(D.origin=="phase").values&D.old_stent.notna().values; t=D.old_stent.values==1
R["old stent AUROC"]={"n":int(os_.sum()),"pos":int(t[os_].sum()),**{a:boot(lambda i:au(i,t,P[a][1]["stent_soft" if a in("BASE","CTL") else "old_stent"]),os_) for a in P}}
im=(D.origin=="finder").values; t2=D.imaging.values==1; oth=(D.kind=="other_device").values
for a in("NEW",):
    s=P[a][1]["imaging"]
    def rec(i):
        n=s[i][oth[i]]; return (s[i][t2[i]]>np.quantile(n,.95)).mean()
    R[f"IVUS or OCT, {a}"]={"n":int(im.sum()),"pos":int(t2[im].sum()),"AUROC":boot(lambda i:au(i,t2,s),im),"recall at 5% false calls":boot(rec,im)}
V={a:json.load(open(f"val_{a}_0.json")) for a in P}; ks=["phase_bacc","device_auroc","structure_acc","left_right_swap","contrast_auroc","stent_auroc","projection_acc"]; R["validation (automatic labels, 3,000)"]={a:{k:V[a][k] for k in ks} for a in V}
def ok(a):
    d=R["phase accuracy, all"][f"{a}-CTL"]; return bool(d[0]>=.02 and d[1]>0 and all(V[a][k]>=V["CTL"][k]-.005 for k in("phase_bacc","structure_acc","contrast_auroc")))
R["VERDICT"]={a:{"phase worth it":ok(a),"imaging output worth it":bool(R[f"IVUS or OCT, {a}"]["AUROC"][0]>=.90 and R[f"IVUS or OCT, {a}"]["recall at 5% false calls"][0]>=.80)} for a in("NEW",)}
json.dump(R,open("result.json","w"),indent=1)
for k,v in R.items(): print(k,json.dumps(v))
