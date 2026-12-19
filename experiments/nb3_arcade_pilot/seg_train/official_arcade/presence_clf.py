"""Step 2: learned class-presence classifier (gradient boosting on per-(image, class) softmax/size features + class id + side).
Trained on ARCADE VAL only: 5-fold CV by image gives out-of-fold probabilities; the submit threshold is chosen on those (fast scorer =
official logic); the final classifier is refit on all VAL and applied once to TEST, scored by the official script.
Usage: python presence_clf.py ARM"""
import sys, json, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
import perclass as PC  # tables(), fast(), official()  (importing runs nothing: guarded below)
ARM = sys.argv[1]; H = PC.H
def design(split):
    F = np.load(f"{H}/feats_{ARM}_{split}.npz")["F"][:, 1:, :]; n = F.shape[0]
    cls = np.tile(np.arange(1, 26), n).reshape(n, 25, 1).astype(np.float32)
    return np.concatenate([F, cls], 2).reshape(n * 25, -1), n
def clf(): return HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, categorical_features=[9], random_state=0)
def score_probs(G, F1, A, p, thr):  # submit class c if prob >= thr and the model drew it (A > 0)
    S = np.zeros_like(G); S[:, 1:] = (p.reshape(-1, 25) >= thr) & (A[:, 1:] > 0)
    extra = (S & ~G).any(1); ng = G.sum(1)
    return float(np.where(extra | (ng == 0), 0.0, np.where(S & G, F1, 0).sum(1) / np.maximum(ng, 1)).mean()), S
v = PC.tables("val", ARM); t = PC.tables("test", ARM)
Xv, nv = design("val"); yv = v[2][:, 1:].reshape(-1).astype(int); Xt, nt = design("test")
oof = np.zeros(len(yv)); img = np.repeat(np.arange(nv), 25)
for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(nv)):
    m = clf().fit(Xv[np.isin(img, tr)], yv[np.isin(img, tr)]); oof[np.isin(img, te)] = m.predict_proba(Xv[np.isin(img, te)])[:, 1]
grid = np.round(np.arange(.05, .96, .01), 2)
cv = [(score_probs(v[2], v[4], v[3], oof, g)[0], g) for g in grid]; best_cv, thr = max(cv)
final = clf().fit(Xv, yv); pt = final.predict_proba(Xt)[:, 1]
fast_t, S = score_probs(t[2], t[4], t[3], pt, thr)
T = np.full(26, 1e9)  # official run: build the submission from S directly
ann, IM, POLY = t[0], t[1], t[5]
sub = {k: cs for k, cs in POLY.items() if S[k[0], k[1]]}
off = PC.official("test", ann, IM, sub, np.zeros(26), f"presence_test_{ARM}")
res = {"arm": ARM, "val_oof_best": best_cv, "threshold": float(thr), "test_fast": fast_t, "test_official": off,
       "val_oof_auc_note": "pooled over classes"}
from sklearn.metrics import roc_auc_score; res["val_oof_auroc"] = float(roc_auc_score(yv, oof)); res["test_auroc"] = float(roc_auc_score(t[2][:, 1:].reshape(-1), pt))
json.dump(res, open(f"{H}/presence_results_{ARM}.json", "w"), indent=1); print(res)
