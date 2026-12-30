import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open("result_B.json")); s=d["per_segment"]; bg="#fcfcfb"; bl,gr="#2a78d6","#77766f"
nm={"left_main":"Left main","prox_lad":"Proximal LAD","mid_lad":"Mid LAD","dist_lad":"Distal LAD","D1":"First diagonal","D2":"Second diagonal","bx":"Intermediate (ramus)","prox_lcx":"Proximal circumflex","mid_lcx":"Mid and distal circumflex","om1":"First marginal","om2":"Second marginal","lvp":"Left posterolateral","prox_rca":"Proximal RCA","mid_rca":"Mid RCA","dist_rca":"Distal RCA","pda":"Posterior descending","posterolateral":"Right posterolateral"}
K=list(nm); y=list(range(len(K)))[::-1]; f,(a,b)=plt.subplots(1,2,figsize=(12.5,7),width_ratios=[1.6,1],layout="constrained",facecolor=bg)
for i,k in zip(y,K): a.plot([s[k]["U5"],s[k]["U6"]],[i,i],color="#c3c2b7",lw=2,zorder=1)
a.scatter([s[k]["U5"] for k in K],y,s=65,color="#eb6834",label="Taught before your names",zorder=2,edgecolor=bg,lw=1.5); a.scatter([s[k]["U6"] for k in K],y,s=65,color=bl,label="Taught after your names",zorder=3,edgecolor=bg,lw=1.5)
a.set_yticks(y,[nm[k] for k in K]); a.set_xlim(-.02,1.02); a.set_xlabel("Share of the vessel given the right name, 30 MHI frames"); a.legend(frameon=False,loc="lower center",bbox_to_anchor=(.45,1),ncol=2)
L=[("Overlap, distal\n(200 ARCADE images)",d["distal"]["delta"]),("Overlap, branches\n(200 ARCADE images)",d["branch"]["delta"]),("Overlap, 17 segments\n(200 ARCADE images)",d["macro17"]["delta"]),("Right names\n(30 MHI frames)",d["delta"])]
for i,(t,(m,lo,hi)) in enumerate(L): c=bl if lo>0 else gr; b.plot([lo,hi],[i,i],color=c,lw=3,alpha=.5); b.scatter([m],[i],s=80,color=c,zorder=3); b.text(m,i+.13,f"{m:+.3f}",ha="center")
b.set_yticks(range(4),[t for t,_ in L]); b.set_ylim(-.5,3.5); b.axvline(0,color="#eb6834",lw=2); b.set_xlabel("After minus before (95% interval)")
for x in (a,b): x.spines[["top","right","left"]].set_visible(False); x.grid(axis="x",color="#e1e0d9",lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_facecolor(bg)
f.suptitle("DeepCORO's own mask decoder also learns your vessel names",x=.01,ha="left",fontsize=15,fontweight="bold"); f.savefig("fig_B.png",dpi=140,facecolor=bg)
