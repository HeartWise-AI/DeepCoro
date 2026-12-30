import sys,json; sys.path.insert(0,"/root/.claude/skills/heartwise-figures")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, hw_figures as hw
hw.apply_style(); R=json.load(open("names310.json")); S=R["per_segment"]
N=dict(prox_rca="Proximal RCA",mid_rca="Mid RCA",dist_rca="Distal RCA",pda="Posterior descending",posterolateral="Right posterolateral",left_main="Left main",prox_lad="Proximal LAD",mid_lad="Mid LAD",dist_lad="Distal LAD",D1="First diagonal",D2="Second diagonal",prox_lcx="Proximal circumflex",mid_lcx="Mid/distal circumflex",om1="First marginal",om2="Second marginal",bx="Ramus",lvp="Left posterolateral")
f,a=plt.subplots(1,3,figsize=(16,6),gridspec_kw=dict(width_ratios=[1,1.1,1.5]))
for i,(k,l) in enumerate((("all","All vessels"),("side","Side branches"),("distal","Distal segments"))):
    m,lo,hi,n=R["combined290-current"][k]; m,lo,hi=100*m,100*lo,100*hi; c=hw.OURS if lo>0 else hw.REF if hi<0 else "#888"
    a[0].errorbar(m,-i,xerr=[[m-lo],[hi-m]],fmt="o",color=c,capsize=3,ms=8); a[0].text(m,-i+.14,f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]",ha="center",fontsize=9)
a[0].axvline(0,color="#999",ls="--",lw=1); a[0].set_yticks([0,-1,-2],["All vessels","Side branches","Distal segments"]); a[0].set_ylim(-2.5,.5); a[0].set_xlim(-5,15); a[0].set_xlabel("Change in vessel pixels given the right name (points)"); a[0].set_title("100 new images: candidate minus current")
L=["17 segments","Side branches","Distal","D1","D2","OM1","OM2","Ramus"]; I=[0,1,3,4,5,6,7,8]; y=np.arange(8)
for k,c,l,o in (("current",hw.REF,"Current teacher",-.18),("combined 290",hw.OURS,"Candidate",.18)):
    v=[R["arcade_val"][k][i] for i in I]; a[1].barh(y+o,v,.34,color=c,label=l); [a[1].text(q+.01,yy+o,f"{q:.2f}",va="center",fontsize=8) for q,yy in zip(v,y)]
a[1].set_yticks(y,L); a[1].invert_yaxis(); a[1].set_xlim(0,.95); a[1].set_xlabel("Dice"); a[1].set_title("200 outside images with expert masks"); a[1].legend(fontsize=8,loc="lower right",frameon=False)
for i,(k,l) in enumerate(N.items()):
    v=S[k]; p,q=100*v["current"],100*v["combined 290"]; a[2].plot([p,q],[-i,-i],color="#bbb",lw=2,zorder=1); a[2].scatter(p,-i,color=hw.REF,s=42,zorder=2); a[2].scatter(q,-i,color=hw.OURS,s=42,zorder=3)
a[2].set_yticks([-i for i in range(len(N))],list(N.values())); a[2].set_xlim(0,103); a[2].set_xlabel("Vessel pixels given the right name (%)"); a[2].set_title("100 new images, by segment")
f.suptitle("DeepCORO segmentation teacher: current (names40_A3, 9,136 training images) vs candidate (side branches from 290 approved images) | Dec 23, 2026",fontsize=12); f.tight_layout(); f.savefig("fig_names310.png",dpi=150)
