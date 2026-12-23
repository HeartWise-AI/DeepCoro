import sys,json; sys.path.insert(0,"/root/.claude/skills/heartwise-figures")
import matplotlib.pyplot as plt, numpy as np, hw_figures as hw
hw.apply_style(); R=json.load(open("combo210.json")); A=R["arcade_val"]; N={"current":"Current teacher","retrained":"Retrained on 210 approved images","override":"Combined (used for the new batch)"}; C={"current":hw.REF,"retrained":"#999999","override":hw.OURS}
cols=[0,1,3,4,5,6,7,8]; L=["17 segments","Five side\nbranches","Distal\nsegments","First\ndiagonal","Second\ndiagonal","First\nmarginal","Second\nmarginal","Ramus"]
f,a=plt.subplots(figsize=(11.5,5))
for j,k in enumerate(N):
    x=np.arange(len(cols))+(j-1)*.27; v=[A[k][c] for c in cols]; a.bar(x,v,.25,color=C[k],label=N[k]); [a.text(p,q+.01,f"{q:.2f}",ha="center",fontsize=8) for p,q in zip(x,v)]
a.set_xticks(range(len(cols)),L); a.set_ylim(0,.85); a.set_ylabel("Overlap with expert masks (Dice)"); a.legend(loc="upper right",frameon=False)
a.set_title("Segmentation teacher names40_A3 (9,136 training images) combined with the network retrained on 210 approved images\nDec 23, 2026 | 200 ARCADE validation images",fontsize=11); f.tight_layout(); f.savefig("fig_combo210.png",dpi=160)
