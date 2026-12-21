"""VESSEL-LOSS ARMS (Robert 2026-12-13 "yes let's do it and use nano banana for segment names as well if arcade didn't label"). Same as
train_seg25v.py (arm A) except on pixels ARCADE does not label:
 arm B: NB3 name where both runs agree on a reliable class (as A); where both runs say vessel but the name is uncertain (disagree / unreliable
        class) -> vessel-presence loss -log(1 - P(background)) (vessel, any segment); both runs background -> background; else ignore.
 arm C: NB3 vessel vs background only (both vessel -> vessel-presence loss, both background -> background, else ignore); names only from ARCADE.
Motivation: inverse scoring (invdice25.py) shows NB3 covers .79 of ARCADE vessel pixels but names only .56 correctly. Usage: train_seg25vv.py SEED DEVICE B|C
Base docstring follows.
25-CLASS VIEW-AWARE NB3 variant of train_seg26.py (Robert 2026-12-13: train the best segmentation model, better than the current one).
Identical model / schedule / selection / test; only the NB3 labels change: out25_view/train (25 ARCADE categories directly, prompt with
ARCADE-derived view), two-run consensus (run 2 finished, Robert 2026-12-13), disagreement -> ignore; NB3 classes whose train label Dice < .20 (check25_train.py,
out25_view/train_check.json; fixed before training) -> ignore instead of trusted. Output mitb2_25v_seed<S>. Original docstring:
Production-format candidate (Robert 2026-12-12: "train three MiT-B2 with 26 class"): smp U-Net, MiT-B2 encoder, 26 classes =
background + ARCADE categories 1-25 (same index scheme as deepcoro/models.py, so it can replace an ensemble member).
Labels on ARCADE TRAIN (998, few-shot examples excluded): ARCADE ground truth (category id); where ARCADE has no label, NB3 two-run
consensus mapped segment -> ARCADE category (prox_rca 1, mid_rca 2, dist_rca 3, pda 4, LM 5, prox/mid/dist LAD 6/7/8, D1 9, D2 10,
prox LCx 11, OM 12, dist LCx 13); NB3 two-run disagreement -> ignore (255) (failure review 2026-12-12: background teaches broken vessels). Selection: ARCADE VAL macro Dice on the
13-segment scorer (26 -> 13 map as eval_frozen_teacher.py). Test: ARCADE TEST read once. Usage: train_seg26.py SEED DEVICE"""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as Fn
from PIL import Image, ImageDraw
import segmentation_models_pytorch as smp
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); from segments import SEGS
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; SEED, DEV, ARM = int(sys.argv[1]), sys.argv[2], sys.argv[3]; assert ARM in ("B", "C")
OUT = f"{H}/seg_train/mitb2_25v{ARM}_seed{SEED}"; os.makedirs(OUT, exist_ok=True); torch.manual_seed(SEED); np.random.seed(SEED)
NAMES = list(SEGS); ID2C = {s: k + 1 for k, (n, (ids, _, _)) in enumerate(SEGS.items()) for s in ids}; PAL = np.array([c for _, c, _ in SEGS.values()])
SEG2CAT = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 16], np.uint8)  # 13-seg index -> ARCADE category id (D2=cat 11 '10', prox LCx=13 '11', OM=14 '12', dist LCx=16 '13')
def load_split(split):
    ann = json.load(open(f"{R}/{split}/annotations/{split}.json")); return ann, sorted(ann["images"], key=lambda i: i["id"])
def gt26(ann, img):
    cat = {c["id"]: c["name"] for c in ann["categories"]}; m = Image.new("L", (512, 512), 0); d = ImageDraw.Draw(m)
    for a in ann["annotations"]:
        if a["image_id"] == img["id"] and cat[a["category_id"]] != "stenosis":
            for p in a["segmentation"]: d.polygon(list(map(float, p)), fill=a["category_id"])
    return np.array(m)
TR_ANN, TR = load_split("train"); CAT = {c["id"]: c["name"] for c in TR_ANN["categories"]}
assert [CAT[int(c)] for c in SEG2CAT[1:]] == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"], [CAT[int(c)] for c in SEG2CAT[1:]]
LUT = np.zeros(27, np.uint8)
for cid, nm in CAT.items(): LUT[cid] = ID2C.get(nm, 0)
FS = {im["id"] for im in json.load(open(f"{R}/train/annotations/train.json"))["images"][:2]}; TR = [i for i in TR if i["id"] not in FS]
from segments25 import PAL as PAL25D, CATS as CATS25
P25 = np.array([PAL25D[c] for c, _, _ in CATS25]); assert [c for c, _, _ in CATS25] == list(range(1, 26))
CHK = json.load(open(f"{H}/out25_view/train_check.json"))["per_category_dice_n"]; NM2ID = {n: c for c, n, _ in CATS25}
BAD = np.array(sorted(NM2ID[n] for n, (d, k) in CHK.items() if d < .20) or [-1]); print("NB3 classes -> ignore:", BAD.tolist(), flush=True)
def nb3(stem, rep):
    p = f"{H}/out25_view/train/{stem}_r{rep}.png"
    if not os.path.exists(p): return None
    x = np.array(Image.open(p).convert("RGB").resize((512, 512), Image.NEAREST)).astype(int)
    dist = np.linalg.norm(x[..., None, :] - P25[None, None], axis=-1); return np.where(dist.min(-1) < 60, dist.argmin(-1) + 1, 0)
def img_arr(split, img): return np.array(Image.open(f"{R}/{split}/images/{img['file_name']}").convert("L").resize((512, 512)), np.float32) / 255.
X, Y, V = [], [], []
for im in TR:
    a, b = nb3(im["file_name"][:-4], 0), nb3(im["file_name"][:-4], 1)  # two-run consensus (Robert 2026-12-13 "might as well finish" run 2)
    if a is None or b is None: continue
    g = gt26(TR_ANN, im); free = g == 0; m = g.copy(); bothv, bothbg = (a > 0) & (b > 0), (a == 0) & (b == 0)
    name = np.where((a == b) & (a > 0) & ~np.isin(a, BAD), a, 255) if ARM == "B" else np.full_like(a, 255)
    m[free] = 255; m[free & bothbg] = 0; m[free & (name != 255)] = name[free & (name != 255)]
    v = free & bothv & (m == 255)  # vessel-presence only (no name)
    X.append(img_arr("train", im)); Y.append(m.astype(np.uint8)); V.append(v)
X, Y, V = np.stack(X), np.stack(Y).astype(np.int64), np.stack(V); print("train images", len(X), "arm", ARM, "named NB3 px", int(((Y > 0) & (Y < 255)).sum()), "vessel-only px", int(V.sum()), flush=True)
VA_ANN, VA = load_split("val"); TE_ANN, TE = load_split("test")
VX = np.stack([img_arr("val", i) for i in VA]); VY = LUT[np.stack([gt26(VA_ANN, i) for i in VA])]
model = smp.Unet("mit_b2", encoder_weights="imagenet", in_channels=3, classes=26).to(DEV)
opt = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-4); EP = 60
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EP * int(np.ceil(len(X) / 8)))
dice_loss = smp.losses.DiceLoss("multiclass", ignore_index=255); fwd = lambda xb: model(xb.repeat(1, 3, 1, 1))
def predict(XS):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(XS), 8): out.append(fwd(torch.from_numpy(XS[i:i + 8])[:, None].to(DEV)).argmax(1).cpu().numpy())
    model.train(); return LUT[np.concatenate(out)]
def seg_dice(P, Yg):
    r = {}
    for k, n in enumerate(NAMES, 1):
        ds = [2 * ((p == k) & (y == k)).sum() / ((p == k).sum() + (y == k).sum()) for p, y in zip(P, Yg) if (y == k).any()]
        r[n] = float(np.mean(ds)) if ds else float("nan")
    vb = [2 * ((p > 0) & (y > 0)).sum() / ((p > 0).sum() + (y > 0).sum()) for p, y in zip(P, Yg)]
    return r, float(np.nanmean(list(r.values()))), float(np.mean(vb))
best, hist = -1, []
for ep in range(EP):
    perm = np.random.permutation(len(X)); t = time.time()
    for i in range(0, len(X), 8):
        j = perm[i:i + 8]; xb = torch.from_numpy(X[j])[:, None].to(DEV); yb = torch.from_numpy(Y[j]).to(DEV); vb = torch.from_numpy(V[j]).to(DEV)
        xb = xb * (0.8 + 0.4 * torch.rand(len(j), 1, 1, 1, device=DEV))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = fwd(xb); loss = Fn.cross_entropy(lo.float(), yb, ignore_index=255) + dice_loss(lo.float(), yb)
            lf = lo.float(); vl = (torch.logsumexp(lf, 1) - torch.logsumexp(lf[:, 1:], 1))[vb]  # -log(1 - P(background)) on vessel-only pixels
            loss = loss + (vl.mean() if vl.numel() else 0.0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    _, md, vd = seg_dice(predict(VX), VY); hist.append(dict(epoch=ep, loss=float(loss), val_macro=md, val_vessel=vd, sec=time.time() - t)); print(json.dumps(hist[-1]), flush=True)
    if md > best: best = md; torch.save(model.state_dict(), f"{OUT}/best.pt")
json.dump(hist, open(f"{OUT}/history.json", "w"))
model.load_state_dict(torch.load(f"{OUT}/best.pt")); TX = np.stack([img_arr("test", i) for i in TE]); TY = LUT[np.stack([gt26(TE_ANN, i) for i in TE])]
P = predict(TX); per, md, vd = seg_dice(P, TY); np.save(f"{OUT}/test_pred.npy", P.astype(np.uint8))
res = dict(model=f"Unet mit_b2 26-class arm {ARM}", seed=SEED, train_images=len(X), best_val_macro=best, best_epoch=int(np.argmax([h["val_macro"] for h in hist])), test_macro_dice=md, test_vessel_dice=vd, test_per_segment=per)
json.dump(res, open(f"{OUT}/test_result.json", "w"), indent=1); print("RESULT", json.dumps(res), flush=True)
