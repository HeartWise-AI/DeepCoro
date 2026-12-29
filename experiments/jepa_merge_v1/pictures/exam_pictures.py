"""Stenosis pictures for new exams, merged model A crops-only version (new masks choose the crops, old masks weight the full views) next to production v19.2. Reading only, no labels, no training.
Usage: exam_pictures.py demo cuda:N | exam_pictures.py run cuda:N EXAMS_DIR   (EXAMS_DIR/exam_XX/*.dcm, de-identified; optional exam_XX/use.json = list of file names to read)"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, os, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent / "why_masks")]
import mixed as M
from mixed import X, np, pd, torch, T, G, amp, crop_fr, crop_tensor, token_fractions
from integrated_model import SEGMENT_CLASSES
import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from integrated_data import load_video_clip
os.umask(0o077); OUT = Path("/volume/DeepCoro/experiments/step3/pacsai_exams_20261228/pictures")
NAME = dict(prox_rca="Proximal RCA", mid_rca="Mid RCA", dist_rca="Distal RCA", pda="PDA", posterolateral="Posterolateral", left_main="Left main", prox_lad="Proximal LAD", mid_lad="Mid LAD", dist_lad="Distal LAD", D1="First diagonal", D2="Second diagonal", prox_lcx="Proximal LCx", mid_lcx="Mid LCx", dist_lcx="Distal LCx", om1="First marginal", om2="Second marginal", bx="Ramus", lvp="LV posterior branch")
D = json.loads((H / "display_scale_crops_only.json").read_text()); T0, KN = D["T0"], D["knots_30_50_70"]  # fitted on validation, same method as production
LAB, COL = ["normal", "mild, under 30%", "30-49%", "50-69%", "70% or more"], ["#4caf50", "#aed581", "#f4d03f", "#ef8f00", "#c62828"]
def cat(raw): return 0 if raw < T0 else int(np.digitize(raw, KN)) + 1
def pct(raw): return float(np.interp(raw, [0, *KN, 100], [0, 30, 50, 70, 100]))
def read(model, dec, a, clips):
    o = M.read(model, dec, a, clips, ["NNAA"])["NNAA"]; dev = model.q.device; c = [x.to(dev, torch.float32) for x in clips]
    full = torch.stack([torch.nn.functional.interpolate(x[:, None], (a.full_res,) * 2, mode="bilinear", align_corners=False)[:, 0] for x in c]); pyr = model.encode_features(full); grid = (X.N_FRAMES // 2, a.full_res // X.PATCH, a.full_res // X.PATCH)
    p = {m: dec[m](pyr.final, full, grid, intermediate=pyr.intermediate).float().softmax(2) for m in "AN"}; sp = X.specs_of(model, c, p["N"], a)[0]; ct = model.encode(torch.stack([crop_tensor(c[s.video], s.boxes, a.crop_res) for s in sp])) if sp else None
    att = model._pool_study(pyr.final, token_fractions(p["A"], grid), ct, crop_fr(model, c, sp, p["N"], a) if sp else None, sp)[2]
    crops = {}
    for gi, g in enumerate(model.groups):
        mine = [s for s in sp if s.group == gi]; w = att[gi].float().cpu().numpy()[:len(mine)] if len(mine) else []
        crops[g] = sorted([(float(x), s.video, s.boxes.cpu().numpy()) for x, s in zip(w, mine)], key=lambda t: -t[0])
    return o, crops, p["N"].argmax(2).cpu().numpy()
def overlay(ax, clip, mask, g, box, f):
    im = clip[f].numpy(); h, w = im.shape; ax.imshow(im, cmap="gray", vmin=0, vmax=1); m = cv2.resize(np.isin(mask[f], SEGMENT_CLASSES[g]).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.any(): ax.contour(m, [.5], colors=["#00e5ff"], linewidths=1.2)
    y0, x0, bh, bw = box; y1, x1 = y0 + bh, x0 + bw; ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#ffd54f", lw=1.5)); ax.axis("off"); return im[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
def picture(name, clips, o, crops, mask, prod, path, n_top=3):
    segs = [g for g in NAME if g != "lvp" and f"{g}_sev" in o]; raw = {g: o[f"{g}_sev"] for g in segs}; sev = {g: pct(raw[g]) for g in segs}; top = [g for g in sorted(segs, key=lambda g: -sev[g]) if crops.get(g)][:n_top]
    fig = plt.figure(figsize=(17, 10)); gs = fig.add_gridspec(2, 1 + n_top, width_ratios=[1.35] + [1] * n_top, wspace=.08, hspace=.16); ax = fig.add_subplot(gs[:, 0]); y = np.arange(len(segs))[::-1]
    ax.barh(y, [sev[g] for g in segs], color=[COL[cat(raw[g])] for g in segs], height=.62)
    for i, g in zip(y, segs): ax.text(sev[g] + 1.5, i, f"{LAB[cat(raw[g])]}  ({100 * o[f'{g}_bin']:.0f}% chance significant)", va="center", fontsize=8.5)
    if prod is not None: ax.plot([float(np.interp(prod[f"{g}_sev"], [0, 23.5, 33.5, 42.5, 100], [0, 30, 50, 70, 100])) for g in segs], y, "k|", ms=13, mew=2, label="production v19.2"); ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.axvline(70, color="#999", lw=.8, ls=":"); ax.set_yticks(y, [NAME[g] for g in segs]); ax.set_xlim(0, 175); ax.set_xticks([0, 25, 50, 70, 100]); ax.set_xlabel("Estimated diameter stenosis, % (scale fitted on 4,647 validation studies)"); ax.spines[["top", "right"]].set_visible(False)
    for k, g in enumerate(top):
        w, v, b = crops[g][0]; area = [np.isin(mask[v][f], SEGMENT_CLASSES[g]).sum() for f in range(len(mask[v]))]; f = int(np.argmax(area)); a1 = fig.add_subplot(gs[0, k + 1]); box = b[f] if b.ndim == 2 else b
        z = overlay(a1, clips[v], mask[v], g, box, f); a1.set_title(f"{NAME[g]}: {LAB[cat(raw[g])]}\nvideo {v + 1}, whole view", fontsize=11, color="black"); a2 = fig.add_subplot(gs[1, k + 1]); a2.imshow(z, cmap="gray", vmin=0, vmax=1, interpolation="bicubic"); a2.set_title("area the model zoomed into", fontsize=10); a2.axis("off")
    fig.suptitle(f"{name} · merged model A, crops-only version (not released) · 2026-12-29 · masks trained on 9,590 images\nblue = vessel segment found by the model, yellow = zoom box; research picture, not a clinical report", fontsize=12.5); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
def exams(folder):
    sys.path.insert(0, "/volume/DeepCoro/deploy/deepcoro_jepa"); import inference as I, tempfile
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        fs = [str(p) for p in d.glob("*.dcm")]; use = d / "use.json"; fs = [f for f in fs if Path(f).name in json.loads(use.read_text())] if use.exists() else fs
        with tempfile.TemporaryDirectory(dir=OUT) as t: clips, names = [], []; [(clips.append(load_video_clip(I.dicom_to_avi(f, t), sampling="peak_s2")), names.append(Path(f).name)) for f in sorted(fs, key=I.order_key)[:12]]
        yield d.name, clips, names
def demo():
    v = M.val(); r = pd.read_parquet(G / "mixed_full_predictions.parquet") if (G / "mixed_full_predictions.parquet").exists() else None; v = v[v.files.map(len).between(4, 10)].iloc[[3, 11]]
    for i, (_, x) in enumerate(v.iterrows()): yield f"demo_{i + 1}", [load_video_clip(f, sampling="peak_s2") for f in sorted(x.files)[:12]], []
if __name__ == "__main__":
    mode, dev = sys.argv[1:3]; assert dev != "cuda:0"; OUT.mkdir(parents=True, exist_ok=True); a, model, dec = M.setup(dev); rows = []
    with torch.inference_mode(), amp(model.q.device):
        for name, clips, names in (demo() if mode == "demo" else exams(sys.argv[3])):
            if not clips: print(name, "no videos to read"); continue
            o, crops, mask = read(model, dec, a, clips); prod = None; pj = OUT / f"{name}_production.json"; prod = json.loads(pj.read_text()) if pj.exists() else None
            json.dump(o, open(OUT / f"{name}_reading.json", "w")); picture(name.replace("_", " ").capitalize(), clips, o, crops, mask, prod, OUT / f"{name}.png"); s = sorted(((o[f"{g}_sev"], g) for g in NAME if g != "lvp"), reverse=True)[:3]; print(name, len(clips), "videos; highest:", ", ".join(f"{NAME[g]} {LAB[cat(x)]}" for x, g in s), flush=True)
    print("PICTURES_DONE")
