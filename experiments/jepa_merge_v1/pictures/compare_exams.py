"""Three multi-vessel validation exams: production v19.2, merged model A crops-only and retrained, zoom crops and stenosis readings next to the cath report. Descriptive, no training, no test data.
Exams = first three in a fixed random order (seed 29) among validation studies of patients outside the mask swap sample with a reported stenosis >= 70% (left main >= 50%) in at least two of RCA / LAD / LCx; counts on the first N of the same order.
The retrained version has the same crops and stenosis outputs as the new masks (only CTO, FFR/iFR and blocked artery parts were refitted). Usage: compare_exams.py cuda:N [N]"""
import exam_pictures as E, subprocess
from exam_pictures import M, X, np, pd, torch, T, G, amp, crop_fr, crop_tensor, token_fractions, SEGMENT_CLASSES, plt, cv2, json, sys, Path, NAME, load_video_clip, H, overlay
from types import SimpleNamespace
OUT = Path("/volume/DeepCoro/experiments/step3/pacsai_exams_20261228/compare"); OUT.mkdir(parents=True, exist_ok=True)
TERR = {"RCA": ["prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral"], "LAD": ["prox_lad", "mid_lad", "dist_lad", "D1", "D2"], "LCx": ["prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "bx"]}
LAB, COL = E.LAB, E.COL; SC = {"production": (10.5, [23.5, 33.5, 42.5]), "crops-only": (E.T0, E.KN)}
def scale_new():
    f = H / "display_scale_new_masks.json"
    if not f.exists():
        q = pd.read_parquet(G / "N_full_predictions.parquet"); q.index = q.index.astype(str); e = pd.read_parquet("/media/data1/models/DeepCoro_Integrated/v19/exports/v19e2_val_segment_predictions_with_probs.parquet"); e["StudyInstanceUID"] = e.StudyInstanceUID.astype(str); e = e.set_index(["StudyInstanceUID", "segment"])
        e["raw_sev"] = q[[c for c in q if c.endswith("_sev")]].rename(columns=lambda c: c[:-4]).stack().reindex(e.index).to_numpy(float); p = OUT / "n_in.parquet"; e.reset_index().to_parquet(p); subprocess.run([sys.executable, "/media/data1/models/DeepCoro_Integrated/v19/evaluation/fit_display_mapping.py", str(p), str(f)], check=True, stdout=subprocess.DEVNULL); p.unlink()
    d = json.loads(f.read_text()); return d["T0"], d["knots_30_50_70"]
def cat(v, k): t, kn = SC[k]; return 0 if v < t else int(np.digitize(v, kn)) + 1
def sevmin(g): return 50 if g == "left_main" else 70
def pick():
    v = M.val(); y = v[[f"{g}_stenosis" for g in NAME if g != "lvp"]]; hit = {t: np.any([v[f"{g}_stenosis"].to_numpy(float) >= 70 for g in s], axis=0) for t, s in TERR.items()}; n = np.sum(list(hit.values()), axis=0)
    s = pd.read_parquet(X.O / "rows.parquet"); ok = (n >= 2) & ~v.patient_id_anon.astype(str).isin(set(s.patient_id_anon.astype(str))) & v.files.map(len).between(5, 12); print("multi-vessel validation studies", int((n >= 2).sum()), "outside the sample", int(ok.sum())); return v[ok].sample(frac=1, random_state=29).reset_index(drop=True)
def full_read(model, dec, a, clips, keys):
    o = M.read(model, dec, a, clips, keys); dev = model.q.device; c = [x.to(dev, torch.float32) for x in clips]; full = torch.stack([torch.nn.functional.interpolate(x[:, None], (a.full_res,) * 2, mode="bilinear", align_corners=False)[:, 0] for x in c]); pyr = model.encode_features(full); grid = (X.N_FRAMES // 2, a.full_res // X.PATCH, a.full_res // X.PATCH)
    p = {m: dec[m](pyr.final, full, grid, intermediate=pyr.intermediate).float().softmax(2) for m in "AN"}; sp = X.specs_of(model, c, p["N"], a)[0]; ct = model.encode(torch.stack([crop_tensor(c[s.video], s.boxes, a.crop_res) for s in sp])) if sp else None
    att = model._pool_study(pyr.final, token_fractions(p["A"], grid), ct, crop_fr(model, c, sp, p["N"], a) if sp else None, sp)[2]; cr = {}
    for gi, g in enumerate(model.groups):
        mine = [s for s in sp if s.group == gi]; w = att[gi].float().cpu().numpy()[:len(mine)]; cr[g] = sorted([(float(x), s.video, s.boxes.cpu().numpy()) for x, s in zip(w, mine)], key=lambda t: -t[0])
    return o, cr, p["N"].argmax(2).cpu().numpy()
def show(ax1, ax2, clips, mask, crops, g):
    if not crops.get(g):
        for a in (ax1, ax2): a.text(.5, .5, "no zoom made\nfor this segment", ha="center", va="center", fontsize=13, color="#c62828"); a.set_xticks([]); a.set_yticks([])
        return
    _, v, b = crops[g][0]; f = int(np.argmax([np.isin(m, SEGMENT_CLASSES[g]).sum() for m in mask[v]])); z = overlay(ax1, clips[v], mask[v], g, b[f], f); ax2.imshow(z, cmap="gray", vmin=0, vmax=1, interpolation="bicubic"); ax2.axis("off"); ax1.text(.02, .02, f"video {v + 1}", transform=ax1.transAxes, color="white", fontsize=9)
def picture(k, row, clips, P, C):
    g3 = sorted([g for g in NAME if g != "lvp" and float(row[f"{g}_stenosis"]) >= sevmin(g)], key=lambda g: -float(row[f"{g}_stenosis"])); seen, top = set(), []
    for g in g3:
        t = next((t for t, s in TERR.items() if g in s), "LM")
        if t not in seen: seen.add(t); top.append(g)
    top = (top + [g for g in g3 if g not in top])[:3]; fig, ax = plt.subplots(len(top), 4, figsize=(17, 4.75 * len(top) + 1), squeeze=False, gridspec_kw=dict(wspace=.04, hspace=.3))
    for i, g in enumerate(top):
        show(ax[i, 0], ax[i, 1], clips, P["mask"], P["crops"], g); show(ax[i, 2], ax[i, 3], clips, C["mask"], C["crops"], g); a, b, c = cat(P["o"]["AAAA"][f"{g}_sev"], "production"), cat(C["o"]["NNAA"][f"{g}_sev"], "crops-only"), cat(C["o"]["NNNN"][f"{g}_sev"], "retrained")
        ax[i, 0].set_title(f"{NAME[g]}, cath report {float(row[f'{g}_stenosis']):.0f}%", fontsize=13, fontweight="bold", loc="left"); ax[i, 1].set_title(f"production reads: {LAB[a]}", fontsize=12); ax[i, 2].set_title(f"crops-only reads: {LAB[b]}", fontsize=12); ax[i, 3].set_title(f"retrained reads: {LAB[c]}", fontsize=12)
    fig.text(.31, .925, "PRODUCTION v19.2", ha="center", fontsize=14, color="#1565c0", fontweight="bold"); fig.text(.71, .925, "CROPS-ONLY and RETRAINED (same zoom)", ha="center", fontsize=14, color="#2e7d32", fontweight="bold")
    fig.suptitle(f"Exam {k}, multi-vessel disease · production v19.2 vs merged model A · 2026-12-29 · new masks trained on 9,590 images\nblue = segment found by the model, yellow = zoom box; research picture, not a clinical report", fontsize=13, y=.985); fig.savefig(OUT / f"exam_{k}.png", dpi=100, bbox_inches="tight"); plt.close(fig)
if __name__ == "__main__":
    dev, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100; SC["retrained"] = scale_new(); print("scales", SC); d = pick().iloc[:n]; a, model, dec = M.setup(dev)
    b = SimpleNamespace(**vars(a)); b.checkpoint = "/volume/DeepCoro/experiments/step3/integrated_v19_occluded_v16e2_run1/epoch_02.pt"; torch.set_num_threads(1); prod, *_ = T.load_model(b); prod.patched_filter, prod.soft_fallback_tau = model.patched_filter, model.soft_fallback_tau; prod.eval(); prod.decoder_checkpointing = False; pd_ = {"A": prod.mask_decoder, "N": prod.mask_decoder}
    ref = pd.read_parquet("/media/data1/models/DeepCoro_Integrated/v19/exports/v19e2_val_segment_predictions_with_probs.parquet"); ref["StudyInstanceUID"] = ref.StudyInstanceUID.astype(str); ref = ref.set_index(["StudyInstanceUID", "segment"]).raw_sev; rows, bad = [], 0.
    with torch.inference_mode(), amp(model.q.device):
        for i, (_, r) in enumerate(d.iterrows()):
            clips = [load_video_clip(f, sampling="peak_s2") for f in sorted(r.files)[:12]]; P, C = {}, {}; P["o"], P["crops"], P["mask"] = full_read(prod, pd_, a, clips, ["AAAA"]); C["o"], C["crops"], C["mask"] = full_read(model, dec, a, clips, ["NNAA", "NNNN"]); bad = max(bad, max(abs(P["o"]["AAAA"][f"{g}_sev"] - ref.get((r.uid, g), np.nan)) for g in model.groups if (r.uid, g) in ref.index))
            if i < 3: picture(i + 1, r, clips, P, C)
            for g in NAME:
                if g == "lvp" or not float(r[f"{g}_stenosis"]) >= sevmin(g): continue
                e = lambda w: float(np.sqrt(np.mean([x[2] * x[3] for x in w[0][2]]) / np.prod(clips[w[0][1]].shape[-2:]))) if w else np.nan
                rows.append(dict(exam=i + 1, seg=g, report=float(r[f"{g}_stenosis"]), crop_prod=len(P["crops"][g]), crop_new=len(C["crops"][g]), side_prod=e(P["crops"][g]), side_new=e(C["crops"][g]), production=cat(P["o"]["AAAA"][f"{g}_sev"], "production"), crops_only=cat(C["o"]["NNAA"][f"{g}_sev"], "crops-only"), retrained=cat(C["o"]["NNNN"][f"{g}_sev"], "retrained")))
            if i in (2, 24, 49, 74): print("done", i + 1, flush=True)
    t = pd.DataFrame(rows); t.to_csv(OUT / "segments.csv", index=False); print("production largest difference from saved", round(bad, 4)); m3 = t[t.exam <= 3]; print(m3.assign(**{c: m3[c].map(lambda x: LAB[x]) for c in ("production", "crops_only", "retrained")}).to_string(index=False))
    print("exams", t.exam.nunique(), "severe segments", len(t)); z = lambda s: f"{int(s.sum())}/{len(s)} ({100 * s.mean():.0f}%)"; br = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]
    for nme, q in (("all", t), ("branches", t[t.seg.isin(br)]), ("distal", t[t.seg.str.startswith("dist")])):
        print(nme, "has a crop: production", z(q.crop_prod > 0), "new", z(q.crop_new > 0)); [print("  read >=70:", c, z(q[c] == 4), " read >=50:", z(q[c] >= 3), " read normal:", z(q[c] == 0)) for c in ("production", "crops_only", "retrained")]
    print("crop side as share of image, median", t[["side_prod", "side_new"]].median().round(3).to_dict()); print("COMPARE_DONE")
