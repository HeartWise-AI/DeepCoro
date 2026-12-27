"""Final V24 vs CTL claim: paired patient bootstrap, 2,000 draws, agreed and fixed-spread scores. Validation only. Rule in NOTE_before_result.md."""
import json,sys,multiprocessing as mp; sys.dont_write_bytecode=True; sys.path.insert(0,'/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v21_seg')
import numpy as np, score_v21 as S
M=['v19','V23_e2','V24_e3','CTL_e2','CTL_e3']; C=S.build('val',M); n=len(C['uids']); pl=C['pl'].reset_index(drop=True); pid=C['pid']; up=np.unique(pid); wh={q:np.flatnonzero(pid==q) for q in up}; rows={}
for i,x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x),[]).append(i)
SD=dict(T2_r17_imaged=.00395,T3_ffr_auroc=.0525,T3_ffr_r=.0736,T4_ifr_auroc=.0231,T4_ifr_r=.0447,cto_auprc_macro=.0132,cto_auprc_micro=.0126,calcif_auprc_macro=.00945,calcif_auprc_micro=.00716)
D='/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v22_rebuild/results/epoch_scores/'
def own(m):
    e=json.load(open(D+m+'.json'))['models']; e=e[[k for k in e if k!='v19'][0]]; return {k:e[k]['sd_minus_v19'] for k in SD}
OWN={m:own(m) for m in M if m not in('v19','V23_e2')}
sc=lambda o,r,sd:sum((.5 if 'auprc' in k else 1)*(o[k]-r[k])/s for k,s in sd.items())/7
BR=['D1','D2','om1','om2','pda','posterolateral']; br=lambda o:float(np.nanmean([o['seg_auroc_'+k] for k in BR]))
pt={m:S.metrics(C,m,np.arange(n),pl) for m in M}
def w(b):
    g=np.random.default_rng(b); idx=np.concatenate([wh[q] for q in g.choice(up,len(up))]); pr=[(k,p) for p,s in enumerate(idx) for k in rows.get(int(s),())]
    return {m:S.metrics(C,m,idx,pl.iloc[[k for k,_ in pr]].assign(row=[p for _,p in pr])) for m in M}
with mp.get_context('fork').Pool(8) as p: B=p.map(w,range(2000),chunksize=5)
q=lambda x:[float(v) for v in np.nanpercentile(x,[2.5,97.5])]; out={'n':n,'draws':len(B)}
for a,b in (('V24_e3','CTL_e2'),('V24_e3','CTL_e3'),('CTL_e3','CTL_e2'),('CTL_e3','V23_e2'),('CTL_e3','v19')):
    o={k:[pt[a][k]-pt[b][k],*q([x[a][k]-x[b][k] for x in B])] for k,v in pt[a].items() if isinstance(v,float) and isinstance(pt[b].get(k),float)}
    o['fixed_score']=[sc(pt[a],pt[b],SD),*q([sc(x[a],x[b],SD) for x in B])]; o['branch6_auroc']=[br(pt[a])-br(pt[b]),*q([br(x[a])-br(x[b]) for x in B])]
    if a in OWN and b in OWN:
        h=lambda x:sc(x[a],x['v19'],OWN[a])-sc(x[b],x['v19'],OWN[b]); o['agreed_score']=[h(pt),*q([h(x) for x in B])]
    out[f'{a}-{b}']=o
json.dump(out,open(sys.argv[1],'w'),indent=1)
W=('agreed_score','fixed_score','branch6_auroc','T1_macro_auroc17','T2_r17_imaged','T2_r_distal3_imaged','cto_auroc_macro','calcif_auroc_macro','thrombus_auroc_macro','T6_occluded_auroc','T3_ffr_auroc','T3_ffr_r','T4_ifr_auroc','T4_ifr_r')
for k in out:
    if '-' in k: print(k,{m:[round(v,4) for v in out[k][m]] for m in out[k] if m in W or m.startswith('seg_auroc_') and m[10:] in BR+['dist_lad','dist_lcx','dist_rca','lvp']})
