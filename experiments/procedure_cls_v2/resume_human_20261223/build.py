import os, pandas as pd, numpy as np, glob, pyarrow.parquet as pq
P="/media/data1/ravram/DeepCORO_Videos/procedure_phase_train_v1"; B="/media/data1/datasets/DeepCoro/procedure_classifier_retrain_20261209/labelbox_phase_v1"
L=pd.read_parquet(P+"/manifest_v2_private.parquet"); m=pd.read_csv(B+"/manifest_private.csv")
MS=["left_coronary","right_coronary","other","graft","catheter","femoral","lv","tavr","aorta","radial","tee_probe","pigtail"]
V="/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2025_VIDEO_LEVEL_VASOVISION_with_split_status_DEEPCORO_JEPA_V2.parquet"
n=set(pq.ParquetFile(V).schema.names); print("Patient_ID" in n); d=pd.read_parquet(V,columns=["StudyInstanceUID","Patient_ID"]).dropna().drop_duplicates("StudyInstanceUID")
s2p=dict(zip(d.StudyInstanceUID.astype(str),d.Patient_ID.astype(str))); q=L[L.Patient_ID.notna()&(L.Patient_ID.astype(str)!="nan")]; s2p={**dict(zip(q.StudyInstanceUID.astype(str),q.Patient_ID.astype(str))),**s2p}; s2p={k:v.split(".")[0] if v.endswith(".0") else v for k,v in s2p.items() if v not in("nan","None","")}
L["pt"]=L.StudyInstanceUID.astype(str).map(s2p); print("classifier rows with a patient ID",round(L.pt.notna().mean(),3)); q=L.dropna(subset=["pt"]).groupby("pt").Split.nunique(); print("patients in more than one classifier split",int((q>1).sum()),"of",len(q)); tp=set(m[m.split=="test"].study.astype(str)); tests=set(L[L.Split=="test"].StudyInstanceUID.astype(str))|tp; testp=set(L[L.Split=="test"].pt.dropna())|{s2p[s] for s in tp if s in s2p}
vals=set(L[L.Split=="val"].StudyInstanceUID.astype(str)); valp=set(L[L.Split=="val"].pt.dropna())
hum_p={s2p[s] for s in tp if s in s2p}
def role(s):
    p=s2p.get(s)
    if s in tp or p in hum_p: return "drop"
    if s in tests or p in testp: return "autotest"
    if p is None: return "score"
    return "score" if s in vals or p in valp else "train"
h=pd.read_csv("private/phase.csv"); h=h[h.batch.str.startswith("phase-train")].drop_duplicates("gk").merge(m,left_on="gk",right_on="global_key"); h=h[h.phase.notna()]
H=pd.DataFrame(dict(path=B+"/videos/"+h.gk+".mp4",study=h.study.astype(str),origin="phase",phase3=h.phase.map({"diagnostic":0,"device":1,"not_coronary":2}).fillna(-1).astype(int),main_structure=h.main_structure.map({k:i for i,k in enumerate(MS)}).fillna(-1).astype(int),
  contrast_t=h.contrast.map({"yes":1.,"no":0.}),old_stent=h.old_stent_visible.map({"yes":1.,"no":0.}),imaging=np.nan,late=h.created>="2026-12-18T17:00",kind=""))
f=pd.read_csv("private/finder.csv").merge(pd.read_csv("/media/data1/datasets/DeepCoro/labelbox_ivus_oct/manifest.csv"),left_on="gk",right_on="global_key"); f=f[f.intravascular_imaging.isin(["oct","ivus","imaging_uncertain","other_device","none"])]
F=pd.DataFrame(dict(path=f.FileName,study=f.StudyInstanceUID.astype(str),origin="finder",phase3=-1,main_structure=-1,contrast_t=np.nan,old_stent=np.nan,imaging=f.intravascular_imaging.isin(["oct","ivus","imaging_uncertain"]).astype(float),late=False,kind=f.intravascular_imaging))
A=pd.concat([H,F],ignore_index=True); A["pt"]=A.study.map(s2p); A["role"]=A.study.map(role); print(pd.crosstab([A.origin,A.kind],A.role)); print(pd.crosstab(A[A.origin=="phase"].phase3,A.role)); print(A[A.origin=="phase"].groupby("role").old_stent.agg(["sum","count"]))
A=A[A.role!="drop"].copy(); g=A.pt.fillna(A.study); u=np.random.default_rng(0).permutation(np.unique(g)); A["fold"]=g.map({k:i%5 for i,k in enumerate(u)}); print(pd.crosstab(A.fold,[A.origin,A.role]))
hs=set(A.study)|set(A.pt.dropna())
r=np.random.default_rng(0); t=L[(L.Split=="train")&~L.StudyInstanceUID.astype(str).isin(hs)&~L.pt.isin(hs)]; T=t.sample(6000,random_state=0).assign(origin="replay"); v=L[L.Split=="val"].sample(3000,random_state=0).assign(origin="val")
R=pd.concat([T,v]); R["path"]=R.avi_path; R["study"]=R.StudyInstanceUID.astype(str); R["imaging"]=np.nan; R["old_stent"]=np.nan; R["fold"]=-1; R["role"]=R.origin; R["late"]=False; R["kind"]=""
A["phase_conf"]=1.0; A["projection"]=-1; A["source"]="human"
K=["path","study","pt","origin","role","fold","kind","late","source","phase3","phase_conf","main_structure","contrast_t","dominance_t","stent_soft","projection","pv_primary_angle","pv_secondary_angle","imaging","old_stent"]
for k in K:
    if k not in A: A[k]=np.nan
X=pd.concat([A[K],R[K]],ignore_index=True); X.to_parquet("private/table.parquet"); print(len(X),X.origin.value_counts().to_dict())
