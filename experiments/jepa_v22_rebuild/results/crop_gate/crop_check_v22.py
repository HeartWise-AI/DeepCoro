"""v22 crop check (copy of v4teacher_prep/scripts/inmodel_crop_check.py, 2026-12-16 ET): v22 init (EchoJEPA encoder + the
same frozen v4 decoder) vs the v21 NEW warm start (v19 e2 encoder + v4 decoder) on ARCADE val (200), in-model, patched filter.
Each bundle is loaded as the trainer loads it (integrated_study.load_model, multilayer_v2); image -> encoder (16 repeated
frames, temporal mean; the mask-retention path) -> mask decoder -> argmax (224) -> crop rule, patched filter. Same bootstrap.

python scripts/inmodel_crop_check.py --device cuda:0  -> gate/inmodel_results.json, gate/inmodel_table.md
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch

HERE = Path(__file__).resolve().parent; V4P = Path("/volume/DeepCoro/experiments/step3/v4teacher_prep")
sys.path.insert(0, str(V4P / "src")); sys.path.insert(0, str(V4P / "scripts")); sys.path.append("/volume/EchoJEPA")
from gate_crop_coverage import GROUPS, TARGET_GROUPS, crop_224, records, table, verdict, fmt  # noqa: E402
from integrated_data import ARCADE_ROOT, CachedMasks, read_arcade  # noqa: E402
STEP3 = Path("/volume/DeepCoro/experiments/step3")
ARMS = {"CTL_v16e2": STEP3 / "v21_prep/warmstart/v19e2_decoder_mixed_v2.pt", "NEW_v16e2_mixed_v2": HERE / "init_v22.pt"}  # names kept for the shared table code: CTL = v21 NEW warm start, NEW = v22 init


@torch.inference_mode()
def predict(path, device):
    from integrated_study import load_model
    tr = json.loads((STEP3 / "integrated_v21_NEW_run1/run_config.json").read_text())["training"]
    args = SimpleNamespace(**{**tr, "checkpoint": str(path), "device": device})
    model, _, _ = load_model(args); model.eval()
    va = CachedMasks(STEP3 / "integrated_arcade_v1/manifest.json", "val")
    preds, sids = [], []
    for i in range(len(va)):
        s = va[i]; image = s["frames"].to(device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            tokens = model.encode_features(image.expand(-1, 16, -1, -1)).temporal_mean(8).stacked()
            logits = model.mask_decoder(tokens, image, (1, image.shape[-2] // 16, image.shape[-1] // 16))
        preds.append(logits.float().argmax(2)[0, 0].cpu().numpy().astype(np.uint8)); sids.append(s["sample_id"])
    del model; torch.cuda.empty_cache()
    return np.stack(preds), sids


def main():
    p = argparse.ArgumentParser(); p.add_argument("--device", default="cuda:0"); a = p.parse_args()
    out = HERE / "crop_check"; (out / "preds").mkdir(parents=True, exist_ok=True)
    P = {}
    for arm, path in ARMS.items():
        P[arm], sids = predict(path, a.device)
    recs = records("val"); n = len(recs); assert sids == [r["sample_id"] for r in recs]
    np.savez_compressed(out / "preds/val_inmodel.npz", **P, sample_id=np.array(sids))
    rng = np.random.default_rng(0); B = [rng.integers(0, n, n) for _ in range(2000)]
    T224 = [read_arcade(r, 224)[1] for r in recs]
    zi = np.load(V4P / "gate/preds/val_integrated_v4t.npz")
    crops = {m: [crop_224(p, t, True) for p, t in zip(P[m], T224)] for m in P}
    for m in ("mixed_v1", "mixed_v2"):
        crops[m] = [crop_224(p, t, True) for p, t in zip(zi[m], T224)]
    tab = table(crops, n, "CTL_v16e2", "NEW_v16e2_mixed_v2", B)
    res = {"inmodel_NEW_vs_CTL_patched": tab, "verdict": verdict(tab),
           "pixel_agreement_inmodel_vs_cached_tokens": {"CTL_vs_mixed_v1": float((P["CTL_v16e2"] == zi["mixed_v1"]).mean()),
                                                        "NEW_vs_mixed_v2": float((P["NEW_v16e2_mixed_v2"] == zi["mixed_v2"]).mean())}}
    (out / "inmodel_results.json").write_text(json.dumps(res, indent=1))
    L = ["| segment | n | CTL in-model (v16 e2) | NEW in-model | NEW - CTL [95% CI] | cached mixed_v1 | cached mixed_v2 |", "|---|---|---|---|---|---|---|"]
    for g, r in tab.items():
        d = r["delta_recall"]; nm = f"**{g}**" if g in TARGET_GROUPS else g
        L.append(f"| {nm} | {r['support']} | {r['CTL_v16e2_recall']:.3f} | {r['NEW_v16e2_mixed_v2_recall']:.3f} | {fmt(d[0])} [{fmt(d[1])}, {fmt(d[2])}] | "
                 f"{r['mixed_v1_recall']:.3f} | {r['mixed_v2_recall']:.3f} |")
    (out / "inmodel_table.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); print(json.dumps({k: v for k, v in res.items() if k != "inmodel_NEW_vs_CTL_patched"}, indent=1))


if __name__ == "__main__":
    main()
