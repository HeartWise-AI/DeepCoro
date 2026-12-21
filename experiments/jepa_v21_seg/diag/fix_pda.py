"""Step 6 (diag/FIX_PDA_PREDECLARATION.md), check A for F1 / F2: the unchanged v4teacher gate (ARCADE val, cached tokens,
patched filter, rule = PREDECLARATION.md section 4), candidate vs mixed_v1.
  python diag/fix_pda.py predict --device cuda:2   -> diag/fix_preds_val.npz (per-group probability maps, float16)
  python diag/fix_pda.py score                     -> diag/fix_gate_results.json"""
import ctypes, argparse, json, sys
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
import numpy as np, torch
V4T = Path("/volume/DeepCoro/experiments/step3/v4teacher_prep"); STEP3 = V4T.parent
sys.path[:0] = [str(V4T / "src"), str(V4T / "scripts")]
import gate_crop_coverage as G
from integrated_model import SEGMENT_CLASSES, _tracked_boxes
HERE = Path(__file__).parent; PRED = HERE / "fix_preds_val.npz"
DEC = {"mixed_v1": STEP3 / "integrated_decoder_mixed_v1/best.pt", "mixed_v2": V4T / "integrated_decoder_mixed_v2/best.pt"}
TAU, MINPX = 0.15, 20


@torch.inference_mode()
def predict(a):
    from torch.utils.data import DataLoader
    from integrated_data import CachedMasks
    from integrated_model import TokenMaskDecoder
    from integrated_train import collate_masks, run_decoder
    va = CachedMasks(STEP3 / "integrated_arcade_v1/manifest.json", "val")
    dl = DataLoader(va, batch_size=8, num_workers=2, collate_fn=collate_masks); out = {}
    for name, path in DEC.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = TokenMaskDecoder(ck["embed_dim"], ck["decoder_width"]).to(a.device); m.load_state_dict(ck["decoder"], strict=True); m.eval()
        am, gp, sids = [], [], []
        for b in dl:
            p = run_decoder(m, b, a.device).float().softmax(2)[:, 0]  # B, C, H, W
            am.append(p.argmax(1).cpu().numpy().astype(np.uint8))
            gp.append(torch.stack([p[:, list(SEGMENT_CLASSES[g])].sum(1) for g in G.GROUPS], 1).half().cpu().numpy()); sids += b["sample_id"]
        out[f"{name}_argmax"] = np.concatenate(am); out[f"{name}_gprob"] = np.concatenate(gp); out["sample_id"] = np.array(sids)
    zi = np.load(G.PRED / "val_integrated_v4t.npz")
    out["argmax_identical_to_gate_preds"] = np.array([np.array_equal(zi[n], out[f"{n}_argmax"]) for n in DEC])
    np.savez_compressed(PRED, **out); print("identical to gate preds:", out["argmax_identical_to_gate_preds"])


def crops(pred224, target224, gprob=None, fallback=None):
    """G.crop_224 (patched) with an optional per-segment mask override: F1 (gprob >= TAU when argmax < MINPX) or F2
    (fallback = the other decoder's crop result when this one has no box)."""
    res = {}; lab = np.repeat(pred224[None].astype(np.int64), 16, axis=0)
    for gi, name in enumerate(G.GROUPS):
        gt = np.isin(target224, SEGMENT_CLASSES[name])
        if not gt.any(): continue
        pm = np.isin(pred224, SEGMENT_CLASSES[name])
        if gprob is not None and pm.sum() < MINPX: pm = gprob[gi].astype(np.float32) >= TAU
        boxes = _tracked_boxes(np.repeat(pm[None], 16, axis=0), target224.shape, min_pixels=MINPX, labels=lab)
        if boxes is None:
            res[name] = fallback[name] if fallback is not None else (0.0, 1, None); continue
        y, x, h, w = boxes[0]
        y0, y1, x0, x1 = max(0, int(y)), min(gt.shape[0], int(np.ceil(y + h))), max(0, int(x)), min(gt.shape[1], int(np.ceil(x + w)))
        inside = np.zeros_like(gt); inside[y0:y1, x0:x1] = True
        res[name] = (float((gt & inside).sum() / gt.sum()), 0, (y0, x0, y1, x1))
    return res


def score(a):
    rng = np.random.default_rng(0); recs = G.records("val"); n = len(recs); B = [rng.integers(0, n, n) for _ in range(2000)]
    z = np.load(PRED); assert list(z["sample_id"]) == [r["sample_id"] for r in recs] and z["argmax_identical_to_gate_preds"].all()
    T = list(np.load(G.PRED / "val_integrated_v4t.npz")["target224"])
    c = {"mixed_v1": [crops(p, t) for p, t in zip(z["mixed_v1_argmax"], T)],
         "mixed_v2": [crops(p, t) for p, t in zip(z["mixed_v2_argmax"], T)]}
    c["F1_mixed_v2_soft"] = [crops(p, t, gprob=g) for p, t, g in zip(z["mixed_v2_argmax"], T, z["mixed_v2_gprob"])]
    c["F2_mixed_v2_union_v1"] = [crops(p, t, fallback=f) for p, t, f in zip(z["mixed_v2_argmax"], T, c["mixed_v1"])]
    c["mixed_v1_soft"] = [crops(p, t, gprob=g) for p, t, g in zip(z["mixed_v1_argmax"], T, z["mixed_v1_gprob"])]
    res = {"rule": "v4teacher_prep/PREDECLARATION.md section 4 (unchanged)", "tau": TAU, "min_pixels": MINPX}
    rep = G.table({k: c[k] for k in ("mixed_v1", "mixed_v2")}, n, "mixed_v1", "mixed_v2", B); res["reproduce_gate_verdict"] = G.verdict(rep)
    for cand in ("F1_mixed_v2_soft", "F2_mixed_v2_union_v1"):
        t = G.table({k: c[k] for k in ("mixed_v1", cand)}, n, "mixed_v1", cand, B); res[cand] = {"table": t, "verdict": G.verdict(t)}
    t = G.table({k: c[k] for k in ("mixed_v1", "mixed_v1_soft")}, n, "mixed_v1", "mixed_v1_soft", B)
    res["descriptive_F1_on_reference_mixed_v1"] = {"verdict": G.verdict(t), "pda": t.get("pda", {}).get("delta_recall")}
    (HERE / "fix_gate_results.json").write_text(json.dumps(res, indent=1))
    for k in ("F1_mixed_v2_soft", "F2_mixed_v2_union_v1"):
        print(k, res[k]["verdict"]); print({g: [round(x, 3) for x in r["delta_recall"]] for g, r in res[k]["table"].items()})
    print("reproduce", res["reproduce_gate_verdict"], "\nF1 on mixed_v1 (descriptive)", res["descriptive_F1_on_reference_mixed_v1"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=("predict", "score")); p.add_argument("--device", default="cuda:2")
    a = p.parse_args(); {"predict": predict, "score": score}[a.cmd](a)
