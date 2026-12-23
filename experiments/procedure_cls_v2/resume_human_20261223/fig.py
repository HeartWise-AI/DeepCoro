import sys, json; sys.path.insert(0,"/root/.claude/skills/heartwise-figures")
import matplotlib.pyplot as plt, numpy as np, hw_figures as hw
hw.apply_style(); R=json.load(open("result.json")); C={"BASE":"#999999","CTL":hw.REF,"NEW":hw.OURS}
N={"BASE":"Version 2, unchanged","CTL":"Same short run, no new labels","NEW":"Same short run + human labels"}
fig,ax=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw=dict(width_ratios=[2.2,1]))
rows=[("phase accuracy, all","Procedure phase\naccuracy"),("device AUROC","Device present\nAUROC"),("structure accuracy","Structure\naccuracy"),("old stent AUROC","Old stent visible\nAUROC")]
for i,(k,l) in enumerate(rows):
    for j,a in enumerate(C):
        m,lo,hi=R[k][a]; x=i+(j-1)*.26; ax[0].bar(x,m,.24,color=C[a],label=N[a] if i==0 else None); ax[0].errorbar(x,m,[[m-lo],[hi-m]],color="#444",lw=1,capsize=2); ax[0].text(x,.03,f"{m:.2f}",ha="center",color="white",fontsize=9)
ax[0].set_xticks(range(4),[f"{l}\n(n={R[k]['n']})" for k,l in rows]); ax[0].set_ylim(0,1.02); ax[0].set_title("Held-out human-labelled videos"); ax[0].legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=3,frameon=False)
r=R["IVUS or OCT, NEW"]
for i,(k,b) in enumerate((("AUROC",.90),("recall at 5% false calls",.80))):
    m,lo,hi=r[k]; ax[1].bar(i,m,.5,color=hw.OURS); ax[1].errorbar(i,m,[[m-lo],[hi-m]],color="#444",lw=1,capsize=3); ax[1].plot([i-.33,i+.33],[b,b],"k--",lw=1.4,label="Bar set before training" if i==0 else None); ax[1].text(i,.03,f"{m:.2f}",ha="center",color="white",fontsize=9)
ax[1].set_xticks([0,1],["AUROC","Share found at\n5% false calls"]); ax[1].set_xlim(-.6,1.6); ax[1].set_ylim(0,1.02); ax[1].set_title(f"New output: IVUS or OCT\n({r['pos']} of {r['n']} videos; 1 confirmed IVUS)"); ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.24),frameon=False)
fig.suptitle("Procedure and view classifier, version 2 resumed | Dec 23, 2026 | 6,000 replayed videos (5,876 readable) + 738 human-labelled",fontsize=11.5); fig.tight_layout(); fig.savefig("resume_human_20261223.png",dpi=170,bbox_inches="tight")
