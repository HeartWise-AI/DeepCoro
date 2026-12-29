"""Merged A crops-only (single file) on 20 validation studies as a check, or the fixed test cohort. No labels are read.
Usage: eval_test_crops.py {check20|test} cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import copy, json, os, sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent / "why_masks")]; os.umask(0o077)
import mixed as M
from mixed import np, pd, torch, T, G, K
from experiment_protocol import file_sha256
SHA = "222c68a31d3260002d765b1375e0dcf94a73371d4f28e3812aed6a638230a737"; CK = G / "merge_A_crops_only.pt"; O = G / "test_read"
SEGS = "prox_rca mid_rca dist_rca pda posterolateral left_main prox_lad mid_lad dist_lad D1 D2 prox_lcx mid_lcx dist_lcx om1 om2 bx lvp".split()
def setup(dev):
    assert file_sha256(str(CK)) == SHA, "checkpoint is not the locked one"; a, model = K.load(dev); sd = torch.load(CK, map_location="cpu", weights_only=False)["state_dict"]; views = {k[19:]: v for k, v in sd.items() if k.startswith("mask_decoder_views.")}; main = {k: v for k, v in sd.items() if not k.startswith("mask_decoder_views.")}
    model.load_state_dict(main, strict=True); dec = {"N": model.mask_decoder, "A": copy.deepcopy(model.mask_decoder)}; dec["A"].load_state_dict(views, strict=True); dec["A"].eval(); model.eval(); return a, model, dec
def main():
    mode, dev = sys.argv[1:3]; assert dev != "cuda:0"
    if mode == "test": assert file_sha256(str(O / "bags.json")) == (O / "bags.sha256").read_text().split()[0], "cohort file changed"; r = json.loads((O / "bags.json").read_text())["studies"]; assert len(r) == 2148
    else: r = json.loads((G / "bags_early.json").read_text())["studies"][:20]
    d = pd.DataFrame([(str(x["StudyInstanceUID"]), list(x["FileNames"])) for x in r], columns=["uid", "files"]).assign(patient_id_anon="blank", **{f"{g}_stenosis": np.nan for g in SEGS}); out = O / f"C_{mode}"; out.mkdir(exist_ok=True); a, model, dec = setup(dev); P = []
    for i in range(0, len(d), 100):
        f = out / f"part_{i:05d}.parquet"
        if not f.exists(): t = time.time(); o = M.rows(a, model, dec, d.iloc[i:i + 100].reset_index(drop=True), ["NNAA"]); q = pd.DataFrame({u: x["NNAA"] for u, x in o.items()}).T.astype(float); q.index.name = "StudyInstanceUID"; assert list(q.index) == d.uid.iloc[i:i + 100].tolist(); q.to_parquet(f"{f}.tmp"); os.replace(f"{f}.tmp", f); print(i, len(q), round(time.time() - t), "s", flush=True)
        P.append(pd.read_parquet(f))
    p = pd.concat(P); assert len(p) == len(d) and not p.index.duplicated().any(); p.to_parquet(out / "predictions.parquet")
    if mode == "check20": q = pd.read_parquet(G / "why_masks/mixed_full_predictions.parquet"); q.index = q.index.astype(str); D = np.nanmax(np.abs(p.to_numpy(float) - q.loc[p.index, p.columns].to_numpy(float))); print("CHECK largest difference from saved validation predictions", D); assert D < 1e-3
    print("EVAL_CROPS_DONE", mode, len(p))
if __name__ == "__main__": main()
