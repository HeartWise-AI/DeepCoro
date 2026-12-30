import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open("result_A.json")); s=d["per_segment"]; bg="#fcfcfb"; bl,gr="#2a78d6","#77766f"
nm={"left_main":"Left main","prox_lad":"Proximal LAD","mid_lad":"Mid LAD","dist_lad":"Distal LAD","D1":"First diagonal","D2":"Second diagonal","bx":"Intermediate (ramus)","prox_lcx":"Proximal circumflex","mid_lcx":"Mid and distal circumflex","om1":"First marginal","om2":"Second marginal","lvp":"Left posterolateral","prox_rca":"Proximal RCA","mid_rca":"Mid RCA","dist_rca":"Distal RCA","pda":"Posterior descending","posterolateral":"Right posterolateral"}
K=list(nm); y=list(range(len(K)))[::-1]
f,(a,b)=plt.subplots(1,2,figsize=(12.5,7),width_ratios=[1.7,1],layout="constrained",facecolor=bg)
for i,k in zip(y,K): a.plot([s[k]["before"],s[k]["names40"]],[i,i],color="#c3c2b7",lw=2,zorder=1)
a.scatter([s[k]["before"] for k in K],y,s=65,color="#eb6834",label="Before your names",zorder=2,edgecolor=bg,lw=1.5); a.scatter([s[k]["names40"] for k in K],y,s=65,color=bl,label="After your names",zorder=3,edgecolor=bg,lw=1.5)
a.set_yticks(y,[nm[k] for k in K]); a.set_xlim(-.02,1.02); a.set_xlabel("Share of the vessel given the right name"); a.legend(frameon=False,loc="lower center",bbox_to_anchor=(.45,1),ncol=2)
for i,(t,k) in enumerate((("Right coronary\n(9 frames)","right"),("Left coronary\n(21 frames)","left"),("All 30 frames","delta"))):
    m,lo,hi=d[k]; c=bl if lo>0 else gr; b.plot([lo,hi],[i,i],color=c,lw=3,alpha=.5); b.scatter([m],[i],s=80,color=c,zorder=3); b.text(m,i+.1,f"{m:+.3f}",ha="center")
b.set_yticks(range(3),["Right coronary\n(9 frames)","Left coronary\n(21 frames)","All 30 frames"]); b.set_ylim(-.5,2.5); b.axvline(0,color="#eb6834",lw=2); b.set_xlabel("After minus before (95% interval)")
for x in (a,b): x.spines[["top","right","left"]].set_visible(False); x.grid(axis="x",color="#e1e0d9",lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_facecolor(bg)
f.suptitle("Learning from your 40 frames improves vessel names on 30 other frames",x=.01,ha="left",fontsize=15,fontweight="bold"); f.savefig("fig_A.png",dpi=140,facecolor=bg)
r=json.load(open("/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/result_blind.json"))
f,(a,b)=plt.subplots(1,2,figsize=(11,4.2),width_ratios=[1,1.7],layout="constrained",facecolor=bg); C={"v4":"#eb6834","nb3_atlas":bl}; L={"v4":"v4","nb3_atlas":"Nano Banana"}
for i,m in enumerate(("v4","nb3_atlas")): a.barh(1-i,r["rating"][m],.5,color=C[m]); a.text(r["rating"][m]+.08,1-i,f'{r["rating"][m]:.1f}',va="center")
a.set_yticks([1,0],["v4","Nano Banana"]); a.set_xlim(0,5); a.set_xlabel("Your average rating (1 worst, 5 best)")
T=(("Renamed","renamed"),("Erased (not a vessel)","erased"),("Added (missed vessel)","added"))
for i,(t,k) in enumerate(T):
    for j,m in enumerate(("v4","nb3_atlas")): p=2-i+.19-.38*j; b.barh(p,100*r[k][m],.34,color=C[m],label=L[m] if i==0 else None); b.text(100*r[k][m]+.6,p,f"{100*r[k][m]:.0f}%",va="center")
b.set_yticks([2,1,0],[t for t,_ in T]); b.set_xlim(0,34); b.set_xlabel("What you changed, as % of the vessel area drawn"); b.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=2)
for x in (a,b): x.spines[["top","right","left"]].set_visible(False); x.grid(axis="x",color="#e1e0d9",lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_facecolor(bg)
f.suptitle("You rated both methods about the same; Nano Banana draws more false vessels",x=.01,ha="left",fontsize=14,fontweight="bold"); f.savefig("/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/fig_blind.png",dpi=140,facecolor=bg)
