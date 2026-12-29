"""Applies rule_231.md: lower-memory v26 against the released v26 outputs, validation only."""
import json,sys,numpy as np,pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score as A, average_precision_score as AP
O=Path("/volume/DeepCoro/experiments/step3/release_v26"); J="/volume/wt/pab-jepa-fixture/inference-models/DeepCORO-JEPA"; sys.path[:0]=["/volume/DeepCoro/experiments/step3","/volume/DeepCoro/experiments/lesions_v1",J]
from experiment_protocol import STENOSIS_SEGMENTS as G, threshold as cut
from score_lesions import SEGS, labels
import display_calibration as dc
def rd(k): x=pd.concat([pd.read_parquet(f) for f in sorted((O/"mem231"/f"{k}_parts").glob("*.parquet"))]); x.index=x.index.astype(str); return x
a=pd.read_parquet(O/"v26_val_predictions.parquet"); a.index=a.index.astype(str); b=rd("diag"); assert len(b)==len(a)==4647 and set(a.index)==set(b.index); b=b.loc[a.index]
F=json.load(open(O/"fit_v26/fit.json")); T=F["thresholds"]; C="/volume/DeepCoro/experiments/cohorts/"
def coh(n): v=pd.read_parquet(C+n+"/val_studies.parquet"); v=v[~v.uid.str.contains("::")]; v.index=v.uid.astype(str); return v.reindex(a.index)
vs,v16=coh("curated_unified_v13"),coh("curated_v16"); ll=labels(); ll.index=ll.index.astype(str); ll=ll.reindex(a.index); S17=[g for g in G if g!="lvp"]; EPI=[g for g in S17 if g not in ("D1","D2","om1","om2","bx")]
def score(p):
    m={}; au=[];r=[]
    for g in S17:
        t=vs[f"{g}_stenosis"].astype(float); ok=t.notna(); y=t[ok]>=cut(g); au.append(A(y,p.loc[ok,f"{g}_bin"])); r.append(np.corrcoef(t[ok],p.loc[ok,f"{g}_sev"])[0,1]); m[f"AUROC {g}"]=au[-1]
    m["stenosis AUROC"],m["stenosis r"]=np.mean(au),np.mean(r)
    y,q=[],[]
    for k,c in (("ffr",.8),("ifr",.89)): t=v16[f"{k}_value"].dropna(); y+=list(t<=c); q+=list(p.loc[t.index,f"{k}_logit"])
    m["FFR/iFR AUROC"]=A(y,q)
    for n,c in (("calcif","calcif_binary"),("thrombus","thrombus"),("cto","cto")): Y=ll[[f"{g}_{c}" for g in SEGS]].to_numpy(float); P=p[[f"{g}_lesion_{n}" for g in SEGS]].to_numpy(float); k=np.isfinite(Y); m[f"{n} AUPRC"]=AP(Y[k],P[k])
    Y=vs[[f"{g}_stenosis" for g in EPI]].to_numpy(float); k=np.isfinite(Y); m["occluded AUPRC"]=AP(Y[k]>=99,p[[f"{g}_occluded" for g in EPI]].to_numpy(float)[k]); return m
ma,mb=score(a),score(b); D={k:mb[k]-ma[k] for k in ma}
def calls(p):
    c={}
    ref=vs[[f"{g}_stenosis" for g in S17]].to_numpy(float); sev=np.column_stack([p[f"{g}_bin"]>(dc.severe_threshold(g,"v26") if dc.severe_threshold(g,"v26") is not None else 9) for g in S17]); c["severe"]=(sev,np.where(np.isfinite(ref),ref>=np.array([cut(g) for g in S17]),np.nan))
    re=vs[[f"{g}_stenosis" for g in EPI]].to_numpy(float); c["occluded"]=(p[[f"{g}_occluded" for g in EPI]].to_numpy()>.45,np.where(np.isfinite(re),re>=99,np.nan))
    for n,col,t in (("thrombus","thrombus",.25),("calcif","calcif_binary",.3415),("cto","cto",.1588)): c[n]=(p[[f"{g}_lesion_{n}" for g in SEGS]].to_numpy()>t,ll[[f"{g}_{col}" for g in SEGS]].to_numpy(float))
    return c
ca,cb=calls(a),calls(b); R={}
for k in ca:
    x,y=ca[k]; w=cb[k][0]; f=lambda z:(z[y==1].mean(),1-z[y==0].mean()); R[k]=dict(changed=float((x!=w).mean()),sens=[float(f(x)[0]),float(f(w)[0])],spec=[float(f(x)[1]),float(f(w)[1])])
pct=lambda p:np.column_stack([[dc.mapped_pct(dict(stenosis_pct=round(float(s),1),prob_significant=float(q),significant=bool(q>T[f"{g}_prob_significant"]["balanced"]),occluded_prob=float(o),occluded=False),"v26") for s,q,o in zip(p[f"{g}_sev"],p[f"{g}_bin"],p[f"{g}_occluded"])] for g in S17])
dp=np.abs(pct(a)-pct(b)); big=float((dp>10).mean())
crit={"1 stenosis":max(abs(D["stenosis AUROC"]),abs(D["stenosis r"]))<=.001,"2 others":all(abs(D[k])<=.003 for k in ("FFR/iFR AUROC","calcif AUPRC","thrombus AUPRC","cto AUPRC","occluded AUPRC")),"3 calls":all(v["changed"]<=.005 and abs(v["sens"][0]-v["sens"][1])<=.005 and abs(v["spec"][0]-v["spec"][1])<=.005 for v in R.values()),"4 display":big<=.001}
pa=pd.read_parquet(O/"v26_val_post_predictions.parquet"); pa.index=pa.index.astype(str); pb=rd("post"); pb=pb.loc[pa.index]; st=[c for c in pa if c.endswith("_stent")]; sc=float(((pa[st].to_numpy()>.0753)!=(pb[st].to_numpy()>.0753)).mean())
out=dict(n=len(a),released=ma,lower_memory=mb,difference=D,calls=R,display=dict(mean=float(dp.mean()),max=float(dp.max()),over_10=big),post_pci=dict(n=len(pa),stent_calls_changed=sc),criteria={k:bool(v) for k,v in crit.items()})
json.dump(out,open(Path(__file__).with_name("result_231.json"),"w"),indent=1); print(json.dumps({k:v for k,v in out.items() if k not in("released","lower_memory")},indent=1))
