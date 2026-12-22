import re,json,numpy as np
p='/volume/DeepCoro/experiments/step3/r_icc_all_versions_v20/r_icc.py'; s=open(p).read().split("def icc(")[0]
s=re.sub(r"MODELS = \{.*?\n(?=TABLE)", "MODELS={v:S+f'integrated_{v}_curated_test_eval_v1/predictions/test_predictions.parquet' for v in ('v4','v6','v12')}\n", s, flags=re.S)
exec(s)
rng=np.random.default_rng(0); out={}
for m,c in cohorts.items():
    c=c[c.group.isin(SEG17)]; P=c.pivot(index='uid',columns='group',values=PRED); T=c.pivot(index='uid',columns='group',values='target')[P.columns]; pid=c.drop_duplicates('uid').set_index('uid').patient_id_anon.reindex(P.index).to_numpy()
    K=MASK.reindex(P.index.astype(str))[list(P.columns)].fillna(True).to_numpy(bool); X=np.where(K,P,np.nan).astype(float); Y=np.where(K,T,np.nan).astype(float); X[np.isnan(Y)]=np.nan; Y[np.isnan(X)]=np.nan
    def r(w):
        w=w[:,None]*~np.isnan(X); x=np.nan_to_num(X); y=np.nan_to_num(Y); n=w.sum(0); mx=(w*x).sum(0)/n; my=(w*y).sum(0)/n
        return float(np.mean(((w*x*y).sum(0)/n-mx*my)/np.sqrt(((w*x*x).sum(0)/n-mx**2)*((w*y*y).sum(0)/n-my**2))))
    up,inv=np.unique(pid,return_inverse=True); b=[r(np.bincount(rng.integers(len(up),size=len(up)),minlength=len(up))[inv].astype(float)) for _ in range(1000)]
    out[m]=[round(r(np.ones(len(X))),4),[round(v,4) for v in np.percentile(b,[2.5,97.5])]]
print(json.dumps(out))
