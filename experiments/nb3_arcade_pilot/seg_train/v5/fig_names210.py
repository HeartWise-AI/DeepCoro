import sys,json; sys.path.insert(0,"/root/.claude/skills/heartwise-figures")
import matplotlib.pyplot as plt, hw_figures as hw
hw.apply_style(); R=json.load(open("names210.json")); S=R["per_segment"]
N=dict(prox_rca="Proximal RCA",mid_rca="Mid RCA",dist_rca="Distal RCA",pda="PDA",posterolateral="Right posterolateral",left_main="Left main",prox_lad="Proximal LAD",mid_lad="Mid LAD",dist_lad="Distal LAD",D1="First diagonal",D2="Second diagonal",prox_lcx="Proximal LCx",mid_lcx="Mid/distal LCx",om1="First marginal",om2="Second marginal",bx="Ramus",lvp="Left posterolateral")
fig,ax=plt.subplots(1,2,figsize=(12.5,6.4),gridspec_kw=dict(width_ratios=[1,1.7]))
for i,(k,l) in enumerate((("all","All vessels"),("branch","Side branches"),("left","Left side"),("right","Right side"))):
    m,lo,hi,n=[*R["diff"][k]]; m,lo,hi=100*m,100*lo,100*hi; c=hw.OURS if lo>0 else hw.REF if hi<0 else "#888"
    ax[0].errorbar(m,-i,xerr=[[m-lo],[hi-m]],fmt="o",color=c,capsize=3,ms=8); ax[0].text(m,-i+.16,f"{m:+.1f} [{lo:+.2f}, {hi:+.2f}]",ha="center",fontsize=9)
ax[0].axvline(0,color="#999",ls="--",lw=1); ax[0].set_yticks([0,-1,-2,-3],["All vessels\n(100 images)","Side branches\n(85)","Left side\n(85)","Right side\n(15)"]); ax[0].set_ylim(-3.5,.6); ax[0].set_xlim(-5,9.5); ax[0].set_xlabel("Change in vessel pixels given the right name (points)"); ax[0].set_title("Retrained minus current teacher")
for i,(k,l) in enumerate(N.items()):
    v=S[k]; ax[1].plot([100*v["old"],100*v["new"]],[-i,-i],color="#bbb",lw=2,zorder=1); ax[1].scatter(100*v["old"],-i,color=hw.REF,s=45,zorder=2,label="Current teacher" if i==0 else None); ax[1].scatter(100*v["new"],-i,color=hw.OURS,s=45,zorder=3,label="Retrained with Robert's images" if i==0 else None)
ax[1].set_yticks([-i for i in range(len(N))],[f"{l} ({S[k]['images']})" for k,l in N.items()]); ax[1].set_xlim(0,103); ax[1].set_xlabel("Vessel pixels given the right name (%)"); ax[1].set_title("By segment (number of images)"); ax[1].legend(loc="upper left",frameon=True)
fig.suptitle("Segmentation teacher names40_A3 (9,136 training images) vs retrained with 190 of Robert's images | Dec 23, 2026\nTested on 100 new images, each left out of training",fontsize=12); fig.tight_layout(); fig.savefig("fig_names210.png",dpi=160,bbox_inches="tight")
