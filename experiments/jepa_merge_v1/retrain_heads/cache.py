"""Save what the CTO, FFR/iFR and blocked artery output parts receive (merged A, new masks), 100 rows per part. Workers share one list through lock files. No test data.
Usage: cache.py plan | cache.py run cuda:N | cache.py check cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode = True
ST = Path("/volume/DeepCoro/experiments/step3"); RUN = ST / "integrated_v19_occluded_v16e2_run1"; G = ST / "merge_v1"; O = G / "retrain_heads"; sys.path[:0] = [str(RUN / "source")]
import numpy as np, pandas as pd, torch
import train_integrated_resumable as T
from experiment_protocol import file_sha256
CK, SHA = G / "merge_A_newmasks.pt", "f168fd18fa214ba0dc361beb559601b454210f6a90e489427b34da23a55257aa"; COH = Path("/volume/DeepCoro/experiments/cohorts"); N = 100
def plan():
    O.mkdir(exist_ok=True); os.chmod(O, 0o700); assert not (O / "rows.parquet").exists(), "rows already fixed"
    c = json.loads((RUN / "run_config.json").read_text()); co = T.load_canonical_cohort(c["cohort_manifest"], c["canonical_cohort_sha256"]); tr, va, _ = T.frozen_rows(c, co, T.ALL_SEGMENTS)
    cto = tr[[f"{g}_cto_lesion_target" for g in T.ALL_SEGMENTS if f"{g}_cto_lesion_target" in tr]].max(axis=1).gt(0); pr = tr.ffr_value.notna() | tr.ifr_value.notna(); keep = cto | pr; rng = np.random.default_rng(19)
    rest = np.flatnonzero(~keep); idx = np.sort(np.r_[np.flatnonzero(keep), rng.choice(rest, 8000 - int(keep.sum()), replace=False)]); t = tr.iloc[idx].copy()
    pats = np.array(sorted(t.patient_id_anon.astype(str).unique())); aside = set(rng.choice(pats, round(.1 * len(pats)), replace=False)); t["part"] = np.where(t.patient_id_anon.astype(str).isin(aside), "aside", "fit"); t["diagnostic"] = ~t.uid.astype(str).str.contains("::")
    pid, uid = set(t.patient_id_anon.astype(str)), set(t.uid.astype(str).str.split("::").str[0]); r = pd.read_parquet(ST / "pci_corelab_study/reserved_2026_patients_v2.parquet"); assert r.pid.nunique() == 71
    test = co[co.eligible_corrected_test.fillna(False).astype(bool)] if "eligible_corrected_test" in co else co[co.Split.eq("test")]; assert len(test) > 1000
    man = pd.read_csv("/media/data1/datasets/DeepCoro/labelbox_reader_study_v1/manifest_private.csv", usecols=["StudyInstanceUID"]).StudyInstanceUID.astype(str); smp = pd.concat([pd.read_parquet(ST / f"test_sample_20261225/sample_{k}.parquet") for k in ("test", "y2025")]); h = co.canonical_patient_hash.astype(str)
    bags = [str(x["StudyInstanceUID"]) for k in ("early", "rest") for x in json.loads((G / f"bags_{k}.json").read_text())["studies"]]; assert len(set(bags)) == 4647 == len(va) and set(bags) == set(va.uid.astype(str))
    for name, p, u in (("validation", set(va.patient_id_anon.astype(str)), set(va.uid.astype(str))), ("test", set(test.canonical_patient_hash.astype(str)), set(test.index.astype(str))), ("readers", set(h[h.index.isin(man)]), set(man)), ("sample", set(smp.pid.astype(str)), set()), ("reserved", set(r.pid.astype(str)), set(r.StudyInstanceUID.astype(str)))):
        a, b = len(pid & p), len(uid & u); print("overlap", name, "patients", a, "studies", b, "of", len(p), len(u)); assert a == b == 0 and len(p) > 0, name
    va = va.copy(); va["part"], va["diagnostic"] = "val", True; d = pd.concat([va, t], ignore_index=True); d.to_parquet(O / "rows.parquet"); os.chmod(O / "rows.parquet", 0o600)
    m = cto.iloc[idx].to_numpy(); q = pr.iloc[idx].to_numpy(); print("rows", len(d), d.part.value_counts().to_dict(), "train cto", int(m.sum()), "pressure", int(q.sum()), "aside diagnostic", int(((t.part == "aside") & t.diagnostic).sum()), "with cto", int(((t.part == "aside") & t.diagnostic & m).sum()), "with pressure", int(((t.part == "aside") & t.diagnostic & q).sum()))
def load(dev):
    assert file_sha256(str(CK)) == SHA; a = SimpleNamespace(**json.loads((RUN / "run_config.json").read_text())["training"]); a.device, a.checkpoint, a.wandb, a.memory_gb, a.side_source = dev, str(CK), False, 18, str(COH / "curated_v21/side_lookup_v21.parquet")  # the 2017-2024 table was deleted 2026-12-21
    torch.set_num_threads(1); T.memory_limit(dev, 18); model, *_ = T.load_model(a); torch.set_num_threads(a.threads);  # rare crash in the random init with 4 threads
    model.patched_filter = bool(getattr(a, "patched_filter", True)); model.soft_fallback_tau = getattr(a, "soft_fallback_tau", None); model.eval(); model.decoder_checkpointing = False; return a, model
def rows_out(model, a, rows):
    hold = {}; f = lambda x: x.detach().float().cpu().numpy(); h1 = model.lesion_pooler.norm.register_forward_hook(lambda m, i, o: hold.__setitem__("z", f(o))); h2 = model.occluded_head.register_forward_pre_hook(lambda m, i: hold.update(feat=f(i[0]), parent=f(i[1]), has_parent=f(i[2]), no_crop=f(i[3]), scalars=f(i[4])))
    data = T.StudyClips(rows, model.groups, a.max_views, sampling=a.frame_sampling, side_lookup=T.side_lookup_for(a, model)); out = []
    with torch.inference_mode():
        for s in T.make_loader(data, a, a.seed + 9000):
            hold.clear(); r = T.measured_forward(model, s["clips"], a, sides=s["side"]); assert len(hold) == 6; ph = r["physiology"]
            out.append(dict(hold, uid=s["uid"], sev=f(r["severity"]), cto=f(r["lesion_cto_logits"]), cto_study=f(r["lesion_cto_study_logit"]).reshape(1), occ=f(r["occluded_logits"]), phys=np.array([float(ph[k].float().reshape(-1)[0]) for k in ("ffr", "ifr", "ffr_logit", "ifr_logit")], np.float32),
                            **{f"y_{k}": s[k].numpy() for k in ("severity", "lesion", "pressure", "pressure_teacher", "lesion_teacher", "lesion_study_teacher", "dominance")}, y_side=np.array([bool((s["side"] == 0).any()), bool((s["side"] == 1).any())])))
    h1.remove(); h2.remove(); return {k: np.array([o[k] for o in out]) if k == "uid" else np.stack([o[k] for o in out]) for k in out[0]}
def run(dev):
    d = pd.read_parquet(O / "rows.parquet"); P = O / "parts"; P.mkdir(exist_ok=True); a, model = load(dev); me = f"{dev} {os.getpid()}"
    for i in range(0, len(d), N):
        f, l = P / f"{i:06d}.npz", P / f"{i:06d}.lock"
        if f.exists(): continue
        try: fd = os.open(l, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd)
        except FileExistsError:
            try: os.kill(int(l.read_text().split()[1]), 0); continue  # its worker is alive
            except (ProcessLookupError, IndexError, ValueError): l.write_text(me)
        t = time.time(); o = rows_out(model, a, d.iloc[i:i+N].reset_index(drop=True)); assert o["uid"].tolist() == d.uid.iloc[i:i+N].astype(str).tolist(); tmp = P / f"{i:06d}.tmp.npz"; np.savez(tmp, **o); os.replace(tmp, f); l.unlink(); print(json.dumps({"start": i, "rows": len(o["uid"]), "seconds": round(time.time() - t), "worker": dev}), flush=True)
    print("CACHE_WORKER_DONE", dev, "parts", len(list(P.glob("*[0-9].npz"))), "of", -(-len(d) // N))
def check(dev):
    d = pd.read_parquet(O / "rows.parquet"); a, model = load(dev); q = pd.read_parquet(G / "N_early/val_predictions.parquet"); q = q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q; v = d[d.uid.astype(str).isin(q.index.astype(str))].iloc[:4]; o = rows_out(model, a, pd.concat([v, d[d.part != "val"].iloc[[0, 4000]]]).reset_index(drop=True)); q.index = q.index.astype(str)
    s = lambda x: 1 / (1 + np.exp(-x)); g = list(model.groups); w = q.loc[v.uid.astype(str)]; D = lambda x, c: float(np.abs(x[:4] - w[c].to_numpy(float)).max()); print("vs saved predictions (max): cto", D(s(o["cto"]), [f"{x}_lesion_cto" for x in g]), "occluded", D(s(o["occ"]), [f"{x}_occluded" for x in g]), "ffr/ifr", D(o["phys"], ["ffr", "ifr", "ffr_logit", "ifr_logit"]), "stenosis points", D(o["sev"], [f"{x}_sev" for x in g]))
    c = lambda k: torch.tensor(o[k]).to(dev); L, Po, H = model.lesion_head, model.lesion_pooler, model.occluded_head
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):  # same precision as the model's own run
        x, z = c("feat"), c("z")[:, 2]; cto = (L.norm(x) * L.weight[2]).sum(-1) + L.bias[2] + torch.einsum("bk,gk->bg", z, Po.segment[2]); st = z @ Po.any[2] + Po.any_bias[2]; oc = torch.stack([H(x[i], c("parent")[i], c("has_parent")[i].bool(), c("no_crop")[i].bool(), c("scalars")[i]) for i in range(len(x))]); ph = model.physiology_head(x)
        E = lambda p, k: (float(np.abs(p.float().cpu().numpy() - o[k]).mean()), float(np.abs(p.float().cpu().numpy() - o[k]).max())); print("rebuilt from saved inputs (mean, max): cto", E(cto, "cto"), "study cto", E(st[:, None], "cto_study"), "occluded", E(oc, "occ"), "ffr/ifr", E(torch.stack([ph[k] for k in ("ffr", "ifr", "ffr_logit", "ifr_logit")], 1), "phys"))
    print({k: (v.shape, str(v.dtype)) for k, v in o.items()}); print("CACHE_CHECK_DONE")
if __name__ == "__main__": {"plan": lambda: plan(), "run": lambda: run(sys.argv[2]), "check": lambda: check(sys.argv[2])}[sys.argv[1]]()
