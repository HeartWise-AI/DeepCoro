"""Inference dataset v3 (2026-12-13 ET): 25-class UNIFORM SYNTAX palette (segments25.py; ARCADE category ids 1-25, colours from the RGB grid
{0,128,255}^3) with a VIEW-AWARE prompt (Robert 2026-12-12/13). v1 and v2 stay unchanged next to it; v3 holds ONLY the new outputs:
- outputs25_test/{plain,rules,view}/<img>_r0.png|json: 50 ARCADE TEST images x 3 prompt arms (plain / orientation rules / ARCADE-derived view + rules)
- outputs25_train/view/<img>_r{0,1}.png|json: 998 ARCADE TRAIN images x 2 runs, view arm
- consensus25_train/<img>.png: uint8, 0 = background, 1-25 = ARCADE category id, 255 = the two runs disagree
- arcade_views.csv (oracle view from ARCADE annotation, arcade_views.py), index.parquet (one row per call), prompts.json, scores.
Never overwrites; temp dir then rename. Usage: python3 package_v3.py"""
import json, glob, os, shutil, hashlib, numpy as np, pandas as pd
from PIL import Image
from segments25 import PAL, CATS, PROMPT, VIEW_RULES
H = os.path.dirname(os.path.abspath(__file__)); B = "/media/data1/datasets/DeepCoro/arcade_nanobanana3_inference"; DST, TMP = f"{B}/v3", f"{B}/.v3_tmp"
assert not os.path.exists(DST), "v3 exists: never overwrite"; shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
P25 = np.array([PAL[c] for c, _, _ in CATS])
def dec(p):
    x = np.array(Image.open(p).convert("RGB").resize((512, 512), Image.NEAREST)).astype(int); d = np.linalg.norm(x[..., None, :] - P25[None, None], axis=-1)
    return np.where(d.min(-1) < 60, d.argmin(-1) + 1, 0)  # index k+1 == CATS order == ARCADE category id
VIEW = {(r.split, r.file_name): r.view for r in pd.read_csv(f"{H}/arcade_views.csv").fillna("").itertuples()}
SRC = [("out25/test", "outputs25_test/plain", "plain", "test"), ("out25_rules/test", "outputs25_test/rules", "rules", "test"),
       ("out25_view/test", "outputs25_test/view", "view", "test"), ("out25_view/train", "outputs25_train/view", "view", "train")]
rows = []
for src, dst, arm, split in SRC:
    os.makedirs(f"{TMP}/{dst}", exist_ok=True)
    for f in sorted(glob.glob(f"{H}/{src}/*.json")):
        stem = os.path.basename(f)[:-5]; m = json.load(open(f)); u = m.get("usage") or {}; png = f[:-5] + ".png"; img = stem.rsplit("_r", 1)[0] + ".png"
        shutil.copy2(f, f"{TMP}/{dst}/{stem}.json"); rel = None
        if os.path.exists(png): rel = f"{dst}/{stem}.png"; shutil.copy2(png, f"{TMP}/{rel}")
        rows.append(dict(arm=f"25class_{arm}", arcade_track="syntax", arcade_split=split, arcade_image=img, repeat=int(stem.rsplit("_r", 1)[1]),
                         view_in_prompt=VIEW.get((split, img), "") if arm == "view" else "", output_png=rel, http=m.get("http"), seconds=m.get("sec"),
                         prompt_tokens=u.get("promptTokenCount"), output_tokens=u.get("candidatesTokenCount"), thinking_tokens=u.get("thoughtsTokenCount")))
os.makedirs(f"{TMP}/consensus25_train", exist_ok=True); cons = []
for a in sorted(glob.glob(f"{H}/out25_view/train/*_r0.png")):
    b = a.replace("_r0.png", "_r1.png")
    if not os.path.exists(b): continue
    x, y = dec(a), dec(b); c = np.where(x == y, x, 255).astype(np.uint8); n = os.path.basename(a).replace("_r0", "")
    Image.fromarray(c).save(f"{TMP}/consensus25_train/{n}"); v = (x > 0) | (y > 0)
    cons.append(dict(arcade_image=n, agree_frac_labelled=float((x == y)[v].mean()) if v.any() else np.nan, labelled_px=int(((c > 0) & (c < 255)).sum())))
idx = pd.DataFrame(rows); idx.to_parquet(f"{TMP}/index.parquet", index=False); pd.DataFrame(cons).to_csv(f"{TMP}/consensus25_train.csv", index=False)
shutil.copy2(f"{H}/arcade_views.csv", f"{TMP}/arcade_views.csv")
for s, d in [("out25/test50_score.json", "scores/test50_plain.json"), ("out25_rules/test50_score.json", "scores/test50_rules.json"),
             ("out25_view/test50_score.json", "scores/test50_view.json"), ("out25/arm_summary.txt", "scores/test50_arm_summary.txt"),
             ("out25_view/train_check.json", "scores/train_check_vs_arcade.json")]:
    os.makedirs(os.path.dirname(f"{TMP}/{d}"), exist_ok=True); shutil.copy2(f"{H}/{s}", f"{TMP}/{d}")
json.dump({"model": "gemini-nano-banana-3 (Google Gemini API, v1beta, default settings, responseModalities IMAGE+TEXT)", "run_date_et": "2026-12-13",
           "palette_category_id_to_rgb": {str(c): list(PAL[c]) for c, _, _ in CATS}, "category_names": {str(c): f"{n} {d}" for c, n, d in CATS},
           "prompt_plain": PROMPT, "prompt_rules": VIEW_RULES + " " + PROMPT,
           "prompt_view_template": "This frame is a {view}. " + VIEW_RULES + " " + PROMPT + "   ({view} from arcade_views.csv; omitted when empty)",
           "code": [f"{H}/{f}" for f in ("segments25.py", "arcade_views.py", "run25.py", "score25.py", "check25_train.py", "chain25v.sh", "chain_seg25v.sh", "package_v3.py")]},
          open(f"{TMP}/prompts.json", "w"), indent=1)
os.rename(TMP, DST)
with open(f"{DST}/SHA256SUMS", "w") as fh:
    for p in sorted(glob.glob(f"{DST}/**/*", recursive=True)):
        if os.path.isfile(p) and not p.endswith("SHA256SUMS"): fh.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, DST)}\n")
print("rows", len(idx), idx.groupby(["arm", "arcade_split", "repeat"]).size().to_dict(), "png", idx.output_png.notna().sum(), "consensus", len(cons))
