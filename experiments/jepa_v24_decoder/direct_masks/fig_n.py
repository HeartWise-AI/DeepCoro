import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
m=json.load(open("score_all.json"))["models"]; a,v=m["N_direct"],m["v19"]; r=json.load(open("result.json")); bg="#fcfcfb"; bl,rd,gr="#2a78d6","#d03b3b","#77766f"
f,(x,y)=plt.subplots(1,2,figsize=(13,7.2),width_ratios=[1.15,1],layout="constrained",facecolor=bg)
nm=[("prox_rca","Proximal RCA"),("mid_rca","Mid RCA"),("dist_rca","Distal RCA"),("pda","Posterior descending"),("posterolateral","Right posterolateral"),("left_main","Left main"),("prox_lad","Proximal LAD"),("mid_lad","Mid LAD"),("dist_lad","Distal LAD"),("D1","First diagonal"),("D2","Second diagonal"),("bx","Intermediate (ramus)"),("prox_lcx","Proximal circumflex"),("mid_lcx","Mid circumflex"),("dist_lcx","Distal circumflex"),("om1","First marginal"),("om2","Second marginal")]
R=[(t,a["seg_r_"+k]["minus_v19"]) for k,t in nm]+[("Seven branches together",r["N_minus_v19"]),("All 17 segments",a["T2_r17_imaged"]["minus_v19"])]
L=[("Stenosis yes/no (AUROC)","T1_macro_auroc17"),("FFR abnormal (AUROC)","T3_ffr_auroc"),("iFR abnormal (AUROC)","T4_ifr_auroc"),("FFR value (correlation)","T3_ffr_r"),("iFR value (correlation)","T4_ifr_r"),("Occlusion (AUPRC)","T6_occluded_auprc"),("CTO (AUPRC)","cto_auprc_macro"),("Calcification (AUPRC)","calcif_auprc_macro"),("Thrombus (AUPRC)","thrombus_auprc_macro")]
for ax,Q,t in ((x,R,"Stenosis %: change in correlation with the report"),(y,[(t,a[k]["minus_v19"]) for t,k in L],"Other readings: change in score")):
    n=len(Q)
    for i,(t2,(d,lo,hi)) in enumerate(Q): c=bl if lo>0 else rd if hi<0 else gr; ax.plot([lo,hi],[n-1-i]*2,color=c,lw=3,alpha=.5); ax.scatter([d],[n-1-i],s=60,color=c,zorder=3)
    ax.set_yticks(range(n),[q[0] for q in Q][::-1]); ax.axvline(0,color="#0b0b0b",lw=1.2); ax.set_xlabel(t+" vs v19.2 (95% interval)"); ax.spines[["top","right","left"]].set_visible(False); ax.grid(axis="x",color="#e1e0d9",lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_facecolor(bg)
f.suptitle("Better masks, without retraining, do not improve v19.2 (4,647 validation studies)",x=.01,ha="left",fontsize=15,fontweight="bold"); f.savefig("fig_n.png",dpi=140,facecolor=bg)
