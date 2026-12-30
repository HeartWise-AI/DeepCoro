import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r=json.load(open("gate_c.json")); d=r["per_segment"]; BG="#fcfcfb"
nm=dict(prox_rca="Proximal RCA",mid_rca="Mid RCA",dist_rca="Distal RCA",pda="Posterior descending",posterolateral="Right posterolateral",left_main="Left main",prox_lad="Proximal LAD",mid_lad="Mid LAD",dist_lad="Distal LAD",D1="First diagonal",D2="Second diagonal",prox_lcx="Proximal circumflex",mid_lcx="Mid circumflex",dist_lcx="Distal circumflex",om1="First marginal",om2="Second marginal",bx="Ramus")
S=[("own","v23 epoch 3's own mask network","#eb6834"),("names40","Taught by the previous teacher (40 of your images)","#898781"),("new","Taught by the new teacher (310 of your images)","#2a78d6")]
K=[k for k in nm if k in d]; y=list(range(len(K)))[::-1]
fig,(a,b)=plt.subplots(1,2,figsize=(13,7),width_ratios=[1.4,1],facecolor=BG); fig.subplots_adjust(left=.15,right=.98,top=.8,bottom=.13,wspace=.5)
for i,k in zip(y,K): v=[d[k][s] for s,_,_ in S]; a.plot([min(v),max(v)],[i,i],color="#c3c2b7",lw=2,zorder=1)
for z,(s,l,c) in enumerate(S): a.scatter([d[k][s] for k in K],y,s=60,color=c,label=l,zorder=2+z,edgecolor=BG,lw=1.5)
a.set_yticks(y,[f"{nm[k]} ({d[k]['n']})" for k in K]); a.set_xlim(-.03,1.03); a.set_xlabel("Overlap with the expert mask (Dice)")
for i,q in enumerate(["distal","branch","all17"]):
    for o,key,c in ((.17,"delta","#eb6834"),(-.17,"new_minus_names40","#898781")):
        m,lo,hi=r[q][key]; b.plot([lo,hi],[i+o,i+o],color=c,lw=2.5); b.scatter([m],[i+o],s=60,color=c,zorder=3); b.text(m,i+o+.07,f"{m:+.3f}",ha="center",color="#0b0b0b")
b.set_yticks([0,1,2],["Distal LAD,\ncircumflex, RCA","Side branches","All 17 segments"]); b.set_ylim(-.6,2.6); b.axvline(0,color="#52514e",lw=1.2); b.set_xlim(-.02,.105); b.set_xlabel("Gain in Dice with the new teacher (95% interval)"); b.set_title("Orange: against v23's own network\nGrey: against the previous teacher",fontsize=10.5,loc="left")
for x in (a,b): [x.spines[s].set_visible(False) for s in ("top","right","left")]; x.grid(axis="x",color="#e1e0d9",lw=.8); x.set_axisbelow(True); x.tick_params(length=0); x.set_facecolor(BG)
fig.suptitle("v24 pre-launch check: mask network before training, 2026-12-23, taught on 9,590 images",x=.02,ha="left",y=.975,fontsize=14,fontweight="bold")
h,l=a.get_legend_handles_labels(); fig.legend(h,l,frameon=False,loc="upper left",bbox_to_anchor=(.015,.935),ncol=3)
fig.text(.02,.02,"200 ARCADE validation images (images per segment in brackets). One training seed. Interval = bootstrap by image. These images served for several choices, so numbers are optimistic.",fontsize=9,color="#52514e")
fig.savefig("fig_gate_c.png",dpi=140,facecolor=BG)
