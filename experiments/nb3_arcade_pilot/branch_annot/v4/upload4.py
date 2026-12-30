"""Uploads branch batch 4 (select4.py) to its own Labelbox project. Safe to rerun."""
import sys, os, json, secrets, numpy as np, pandas as pd, labelbox as lb, labelbox.types as T
H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; B = f"{H}/branch_annot/v4"; W = f"{B}/work"; sys.path[:0] = [H, f"{H}/blind_read"]; from labelbox_blind import PAL, TOOLS
NAME = "DeepCORO segmentation branches v4 (2026-12)"; K = pd.read_csv(f"{W}/selection.csv"); M = np.load(f"{W}/prefill.npy"); assert len(K) == len(M) == 100
E = np.zeros((512, 512), bool); E[:20] = E[-20:] = True; E[:, :20] = E[:, -20:] = True
for ys in (slice(0, 61), slice(451, 512)):
    for xs in (slice(0, 112), slice(400, 512)): E[ys, xs] = True
print("border pixels removed", int((M[:, E] > 0).sum()), "of", int((M > 0).sum())); M[:, E] = 0; np.save(f"{W}/prefill_uploaded.npy", M)
c = lb.Client(api_key=open(os.path.expanduser("~/.labelbox_key")).read().strip()); idf = f"{B}/project_ids.json"; ids = json.load(open(idf)) if os.path.exists(idf) else {}; save = lambda: json.dump(ids, open(idf, "w"), indent=1)
if "dataset_id" not in ids: ids["dataset_id"] = c.create_dataset(name=NAME + " frames").uid; save()
have = c.get_data_row_ids_for_global_keys(list(K.global_key))["results"]; todo = [{"row_data": f"{W}/img/{g}.png", "global_key": g, "external_id": g} for g, h in zip(K.global_key, have) if not h]
if todo: t = c.get_dataset(ids["dataset_id"]).create_data_rows(todo); t.wait_till_done(); print("uploaded", len(todo), "errors", t.errors)
if "project_id" not in ids:
    p = c.create_project(name=NAME, media_type=lb.MediaType.Image); ids["project_id"] = p.uid; save()
    p.connect_ontology(c.get_ontology(json.load(open(f"{H}/blind_read/project_ids.json"))["ontology_id"])); p.upsert_instructions(f"{B}/reader_instructions.html")
p = c.get_project(ids["project_id"])
if "batch" not in ids: ids["batch"] = p.create_batch("branches-r4", global_keys=list(K.global_key), priority=1).uid; save()
if "mal" not in ids:
    L = []
    for r, m in zip(K.itertuples(), M):
        rgb = np.zeros((512, 512, 3), np.uint8); cs = [int(x) for x in np.unique(m) if x]
        for x in cs: rgb[m == x] = PAL[x]
        md = T.MaskData(arr=rgb); L.append(T.Label(data={"global_key": r.global_key}, annotations=[T.ObjectAnnotation(name=TOOLS[x], value=T.Mask(mask=md, color=tuple(PAL[x]))) for x in cs if (m == x).sum() >= 20]))
    j = lb.MALPredictionImport.create_from_objects(c, ids["project_id"], "prefill-" + secrets.token_hex(3), L); j.wait_till_done(); print("pre-fill", j.state, "masks", sum(len(l.annotations) for l in L), "errors", len(j.errors or [])); ids["mal"] = j.uid; save()
print("to label", p.get_overview().to_label, "https://app.labelbox.com/projects/" + ids["project_id"])
