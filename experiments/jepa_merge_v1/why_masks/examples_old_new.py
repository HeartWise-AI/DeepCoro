"""Side-by-side old and new masks on public ARCADE validation images only (no MHI images), from the blinded review panels. First 5 ARCADE panels in order, plus the old-mask win(s) if any."""
import json, collections, cv2, numpy as np
W = "/volume/DeepCoro/experiments/step3/merge_v1/why_masks"; K = {x["panel"]: x for x in json.load(open(f"{W}/panel_key_do_not_open.json"))}; V = {int(r["panel"]): r for f in (1, 2) for r in json.load(open(f"{W}/review_{f}.json"))}
def win(p): b = V[p]["better"]; return b if b not in "XY" else K[p]["X"] if b == "X" else {"new": "old", "old": "new"}[K[p]["X"]]
res = {p: win(p) for p in K}; print("arcade", collections.Counter(res[p] for p in K if K[p]["source"] == "arcade"), "mhi", collections.Counter(res[p] for p in K if K[p]["source"] == "mhi")); ar = [p for p in K if K[p]["source"] == "arcade"]
odd = [p for p in ar if res[p] == "old"]; tie = [p for p in ar if res[p] not in ("old", "new")]; pick = ar[:5] + [p for p in (odd or tie)[:1] if p not in ar[:5]]; R = 640; rows = []
for p in pick:
    assert K[p]["source"] == "arcade"; im = cv2.imread(f"{W}/panels/{p:03d}.png"); f, h, x, y = im[:R, :R], im[:R, R:], im[R:, :R], im[R:, R:]; o, n = (y, x) if K[p]["X"] == "new" else (x, y); cells = []
    for c, t in ((f, "Angiogram"), (h, "Human labels"), (o, "Old masks" + (" (judged better)" if res[p] == "old" else "")), (n, "New masks" + (" (judged better)" if res[p] == "new" else ""))):
        c = c.copy(); c[:36, :260] = 0; b = np.full((46, R, 3), 255, np.uint8); cv2.putText(b, t, (8, 33), 0, .95, (0, 0, 0), 2, cv2.LINE_AA); cells.append(cv2.copyMakeBorder(np.vstack([b, c]), 0, 8, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    rows.append(np.hstack(cells)); print(p, res[p], "|", V[p]["better_reason"][:200].replace("X", "NEW" if K[p]["X"] == "new" else "OLD").replace("Y ", "OLD " if K[p]["X"] == "new" else "NEW "))
g = np.vstack(rows); T = np.full((110, g.shape[1], 3), 255, np.uint8); cv2.putText(T, "Merged model A, old vs new vessel masks, public ARCADE images, 2026-12-29", (12, 45), 0, 1.35, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(T, "New masks trained on 9,590 images. First five review images in order, then one the new masks did not win (if any).", (12, 92), 0, 1.0, (70, 70, 70), 2, cv2.LINE_AA)
g = np.vstack([T, g]); s = 1700 / g.shape[1]; cv2.imwrite("examples_old_new_arcade_20261229.png", cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)); print("size", int(g.shape[0] * s))
