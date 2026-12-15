"""Step 6 check B (diag/FIX_PDA_PREDECLARATION.md): the gate rule in-model, through the v21 warm start's encoder (v19.2 = v19 e2).
CTL = v19 e2 as is (its decoder body must equal mixed_v1: frozen since v15). NEW = v19 e2 with the 30 decoder-body tensors
replaced by mixed_v2's (as v4teacher_prep/scripts/make_warmstart.py, in memory), crops with F1 (soft fallback) and plain.
ARCADE val 200 -> encoder (16 repeated frames, temporal mean) -> decoder -> 224 maps -> fix_pda.crops -> G.table / G.verdict.
python diag/inmodel_v19.py --device cuda:2 -> diag/inmodel_v19_results.json"""
import ctypes, argparse, json, sys
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
HERE = Path(__file__).parent; V4T = Path("/volume/DeepCoro/experiments/step3/v4teacher_prep"); STEP3 = V4T.parent
sys.path[:0] = [str(V4T / "src"), str(V4T / "scripts"), str(HERE)]; sys.path.append("/volume/EchoJEPA")
import gate_crop_coverage as G
from fix_pda import crops
from integrated_model import SEGMENT_CLASSES
from integrated_data import CachedMasks, read_arcade
V19 = STEP3 / "integrated_v19_occluded_v16e2_run1"


@torch.inference_mode()
def run(model, device, split="val"):
    if split == "val":
        va = CachedMasks(STEP3 / "integrated_arcade_v1/manifest.json", "val"); items = [(va[i]["frames"], va[i]["sample_id"]) for i in range(len(va))]
    else:  # ARCADE test, descriptive only: same preprocessing as the cache (224 INTER_AREA grey / 255), checked on val
        items = [(torch.from_numpy(read_arcade(r, 224)[0]).float()[None] / 255, r["sample_id"]) for r in G.records(split)]
    am, gp, sids = [], [], []
    for fr, sid in items:
        image = fr.to(device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.encode_features(image.expand(-1, 16, -1, -1)).temporal_mean(8).stacked()
            logits = model.mask_decoder(tokens, image, (1, image.shape[-2] // 16, image.shape[-1] // 16))
        p = logits.float().softmax(2)[0, 0]
        am.append(p.argmax(0).cpu().numpy().astype(np.uint8))
        gp.append(torch.stack([p[list(SEGMENT_CLASSES[g])].sum(0) for g in G.GROUPS]).half().cpu().numpy()); sids.append(sid)
    return np.stack(am), np.stack(gp), sids


def main():
    a = argparse.ArgumentParser(); a.add_argument("--device", default="cuda:2"); a.add_argument("--split", default="val"); a = a.parse_args()
    from integrated_study import load_model
    tr = json.loads((V19 / "run_config.json").read_text())["training"]
    model, _, _ = load_model(SimpleNamespace(**{**tr, "checkpoint": str(V19 / "epoch_02.pt"), "device": a.device})); model.eval()
    v1 = torch.load(STEP3 / "integrated_decoder_mixed_v1/best.pt", map_location="cpu", weights_only=False)["decoder"]
    v2 = torch.load(V4T / "integrated_decoder_mixed_v2/best.pt", map_location="cpu", weights_only=False)["decoder"]
    sd = model.mask_decoder.state_dict()
    body_is_v1 = all(torch.equal(sd[k].cpu(), v1[k]) for k in v1)
    P = {"CTL_v19e2": run(model, a.device, a.split)}
    model.mask_decoder.load_state_dict({**sd, **{k: v.to(sd[k].device) for k, v in v2.items()}}, strict=True)
    P["NEW_v19e2_mixed_v2"] = run(model, a.device, a.split)
    recs = G.records(a.split); n = len(recs); assert P["CTL_v19e2"][2] == [r["sample_id"] for r in recs]
    T = [read_arcade(r, 224)[1] for r in recs]
    rng = np.random.default_rng(0); B = [rng.integers(0, n, n) for _ in range(2000)]
    c = {"CTL": [crops(p, t) for p, t in zip(P["CTL_v19e2"][0], T)],
         "NEW_plain": [crops(p, t) for p, t in zip(P["NEW_v19e2_mixed_v2"][0], T)],
         "NEW_F1": [crops(p, t, gprob=g) for p, t, g in zip(P["NEW_v19e2_mixed_v2"][0], T, P["NEW_v19e2_mixed_v2"][1])]}
    res = {"v19e2_decoder_body_equals_mixed_v1": body_is_v1}
    for k in ("NEW_F1", "NEW_plain"):
        t = G.table({"CTL": c["CTL"], k: c[k]}, n, "CTL", k, B)
        res[k] = {"verdict": G.verdict(t), "table": t}
        print(k, res[k]["verdict"]); print({g: [round(x, 3) for x in r["delta_recall"]] + [round(r["CTL_recall"], 3)] for g, r in t.items()})
    (HERE / f"inmodel_v19_results_{a.split}.json").write_text(json.dumps(res, indent=1)); print("body_is_v1", body_is_v1)


if __name__ == "__main__":
    main()
