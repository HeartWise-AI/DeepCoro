"""Blind read on Labelbox: v4 segmentation vs Nano Banana + atlas, 30 anonymized MHI key frames (Robert 2026-12-19:
"send them to labelbox for me to annotate and ill pick which one are best ... test blindly ... click on it and reassign the class").

Design (written before any read):
- 30 frames of mhi_keyframes_nb3/v3 (train split only, anonymized as for NB3): the 14 frames of the earlier comparison sheet that pass
  the faint/collimated filter + 16 random filter-passing frames with a confident left/right side (seed 20261219).
- Each frame is uploaded twice, once pre-filled with each method's 25-segment mask (Labelbox editable raster masks). Methods are hidden:
  random global keys; the frame-method mapping is in work/key_map.csv (600, server only). Round 1 = one random method per frame,
  round 2 = the other method, so the two versions of a frame are not seen back to back.
- Nano Banana pieces it left unnamed (white) are dropped so the colour scheme cannot reveal the method; its masks are still drawn
  differently (smoother, thicker), so blinding is partial.
- Per row the reader rates the pre-fill 1-5 (global question, required), ticks the main problems, and corrects the mask
  (reassign a segment's class, erase, draw missing segments).
Read-out (analysis_blind.py, after the read): primary = paired rating NB3+atlas minus v4 per frame (mean, bootstrap 95% CI, Wilcoxon);
secondary = share of pre-filled vessel pixels whose class the reader changed or erased, and pixels the reader added, per method.
Decision: NB3+atlas is preferred for MHI labels if its mean rating is higher with the CI above 0 and its changed-pixel share is not
higher; otherwise v4. The corrected masks are kept as 60 reader-checked MHI labels either way.
Usage: python labelbox_blind.py [--dry-run]"""
import sys, os, json, secrets, numpy as np, pandas as pd
from PIL import Image
H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; B = f"{H}/blind_read"; W = f"{B}/work"; D = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
sys.path.insert(0, H); from segments25 import CATS, PAL, allowed_cats
NAME = "DeepCORO segmentation blind read v1 (2026-12)"; DRY = "--dry-run" in sys.argv
TOOLS = {c: f"{code} {name}" for c, code, name in CATS}
Q_RATE = "Overall, how correct is this segmentation?"; RATES = ["1 mostly wrong", "2 many errors", "3 some errors", "4 minor errors", "5 correct as is"]
Q_PROB = "Main problems (tick all that apply)"; PROBS = ["wrong segment names", "missing vessels", "invented vessels", "wrong shape or position", "none"]

def nb3_labels(sd):
    sys.argv_bak = sys.argv; sys.argv = ["x", "score"]
    import importlib.util; spec = importlib.util.spec_from_file_location("pm", f"{H}/maskcond/pilot_maskcond.py"); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
    sys.argv = sys.argv_bak; rd = pm.decoder(); out = []
    for r in sd.itertuples():
        lab, _ = rd(np.array(Image.open(f"{W}/X/{r.frame_id}.png").convert("RGB").resize((512, 512), Image.NEAREST)).astype(np.int64))
        n = (lab > 0) & (lab != 255); lab[n & ~np.isin(lab, allowed_cats(r.side, r.dominance))] = 0; lab[lab == 255] = 0; out.append(lab.astype(np.uint8))
    return np.stack(out)

def main():
    sd = pd.read_csv(f"{W}/side30.csv"); V4 = np.load(f"{W}/v4_30.npy")
    for k, r in enumerate(sd.itertuples()):  # v4 output also gets the side rule, as in the sheets
        V4[k][(V4[k] > 0) & ~np.isin(V4[k], allowed_cats(r.side, r.dominance))] = 0
    NB = nb3_labels(sd); np.save(f"{W}/nb3_30.npy", NB); np.save(f"{W}/v4_30_side.npy", V4)
    km = f"{W}/key_map.csv"
    if os.path.exists(km): K = pd.read_csv(km)
    else:
        rng = np.random.default_rng(20261219); rows = []
        for k, f in enumerate(sd.frame_id):
            first = rng.choice(["v4", "nb3_atlas"])
            for m in ("v4", "nb3_atlas"): rows.append({"frame_id": f, "idx": k, "method": m, "round": 1 if m == first else 2, "global_key": "dcsb-" + secrets.token_hex(8)})
        K = pd.DataFrame(rows); K = K.sample(frac=1, random_state=7).reset_index(drop=True); K.to_csv(km, index=False); os.chmod(km, 0o600)
    print(K.groupby(["round", "method"]).size().to_dict())
    os.makedirs(f"{W}/img", exist_ok=True)
    for r in K.itertuples():
        p = f"{W}/img/{r.global_key}.png"
        if not os.path.exists(p): Image.open(f"{D}/frames/{r.frame_id}.png").convert("L").resize((512, 512)).save(p)
    if DRY: print("dry run: no upload"); return
    import labelbox as lb, labelbox.types as T
    client = lb.Client(api_key=open(os.path.expanduser("~/.labelbox_key")).read().strip()); idsf = f"{B}/project_ids.json"
    ids = json.load(open(idsf)) if os.path.exists(idsf) else {}
    if "dataset_id" not in ids: ids["dataset_id"] = client.create_dataset(name=NAME + " frames").uid
    ds = client.get_dataset(ids["dataset_id"])
    have = client.get_data_row_ids_for_global_keys(list(K.global_key))["results"]
    todo = [{"row_data": f"{W}/img/{g}.png", "global_key": g, "external_id": g} for g, h in zip(K.global_key, have) if not h]
    if todo: t = ds.create_data_rows(todo); t.wait_till_done(); print("uploaded", len(todo), "errors", t.errors)
    if "ontology_id" not in ids:
        from labelbox import Classification as C, Option as O, OntologyBuilder, Tool
        tools = [Tool(tool=Tool.Type.RASTER_SEGMENTATION, name=TOOLS[c], color="#%02x%02x%02x" % tuple(PAL[c])) for c in sorted(TOOLS)]
        cls = [C(class_type=C.Type.RADIO, name=Q_RATE, required=True, options=[O(value=v) for v in RATES]),
               C(class_type=C.Type.CHECKLIST, name=Q_PROB, options=[O(value=v) for v in PROBS]), C(class_type=C.Type.TEXT, name="Comment")]
        ids["ontology_id"] = client.create_ontology(NAME, OntologyBuilder(tools=tools, classifications=cls).asdict(), media_type=lb.MediaType.Image).uid
    if "project_id" not in ids:
        p = client.create_project(name=NAME, media_type=lb.MediaType.Image); ids["project_id"] = p.uid
        p.connect_ontology(client.get_ontology(ids["ontology_id"])); p.upsert_instructions(f"{B}/reader_instructions.html")
    proj = client.get_project(ids["project_id"]); json.dump(ids, open(idsf, "w"), indent=1)
    if "batches" not in ids:
        ids["batches"] = {}
        for rd_, prio in ((1, 1), (2, 5)):
            g = list(K.global_key[K["round"] == rd_]); ids["batches"][f"round{rd_}"] = proj.create_batch(f"round{rd_}", global_keys=g, priority=prio).uid
        json.dump(ids, open(idsf, "w"), indent=1)
    if "mal" not in ids:
        labels = []
        for r in K.itertuples():
            lab = (V4 if r.method == "v4" else NB)[r.idx]; rgb = np.zeros((512, 512, 3), np.uint8); anns = []
            for c in np.unique(lab):
                if c == 0: continue
                rgb[lab == c] = PAL[int(c)]
            md = T.MaskData(arr=rgb)
            for c in np.unique(lab):
                if c == 0 or (lab == c).sum() < 20: continue
                anns.append(T.ObjectAnnotation(name=TOOLS[int(c)], value=T.Mask(mask=md, color=tuple(PAL[int(c)]))))
            labels.append(T.Label(data={"global_key": r.global_key}, annotations=anns))
        job = lb.MALPredictionImport.create_from_objects(client, ids["project_id"], "prefill-" + secrets.token_hex(3), labels)
        job.wait_till_done(); print("MAL state", job.state, "errors", (job.errors or [])[:3]); ids["mal"] = job.uid if hasattr(job, "uid") else "done"
        json.dump(ids, open(idsf, "w"), indent=1)
    print("https://app.labelbox.com/projects/" + ids["project_id"])

if __name__ == "__main__": main()
