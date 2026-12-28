import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("result_newA.json")); G = [("left_main","Left main"),("prox_lad","Proximal LAD"),("mid_lad","Mid LAD"),("dist_lad","Distal LAD"),("D1","First diagonal"),("D2","Second diagonal"),("bx","Ramus"),("prox_lcx","Proximal LCx"),("mid_lcx","Mid LCx"),("dist_lcx","Distal LCx"),("om1","First marginal"),("om2","Second marginal"),("prox_rca","Proximal RCA"),("mid_rca","Mid RCA"),("dist_rca","Distal RCA"),("pda","PDA"),("posterolateral","Right posterolateral")]
M = [("production","Production v19.2 (old masks)","#8a8a8a","o"),("merged_A","Model A, old masks","#2a5caa","D"),("merged_A_new","Model A, new masks","#d1742c","s")]
fig, ax = plt.subplots(1, 2, figsize=(13, 7.6), sharey=True)
for x, s, t in ((ax[0], "arcade", "ARCADE validation, 200 images"), (ax[1], "mhi", "MHI frames corrected by Robert, 70 images")):
    p = r[s]["per_segment"]
    for i, (g, n) in enumerate(G):
        v = [p[g][m] for m, *_ in M]; x.plot([min(v), max(v)], [i, i], color="#dddddd", lw=3, zorder=1)
        for (m, l, c, k), dy in zip(M, (-.13, .13, 0)): x.scatter(p[g][m], i + dy, color=c, marker=k, s=48, zorder=3, label=l if i == 0 else None)
        x.text(1.01, i, f"n={p[g]['n']}", va="center", fontsize=8.5, color="#666666")
    a = r[s]["all17"]; x.set_title(f"{t}\nAverage: {a['production']:.2f} production, {a['merged_A']:.2f} A old, {a['merged_A_new']:.2f} A new", fontsize=11); x.set_xlim(0, 1); x.set_xlabel("Mask overlap with human labels (Dice, 1 = perfect)"); x.spines[["top", "right"]].set_visible(False); x.grid(axis="x", alpha=.25)
ax[0].set_yticks(range(len(G))); ax[0].set_yticklabels([n for _, n in G]); ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
fig.suptitle("DeepCORO merged model A, old and new vessel masks by segment, Dec 28, 2026\nNew mask part of model A fitted on 9,590 images; v19.2 trained on 34,145 studies", fontsize=11.5); fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig("masks_newA_20261228.png", dpi=140)
