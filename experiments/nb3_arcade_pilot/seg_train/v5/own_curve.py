"""prereg_own_curve.md. python own_curve.py cuda:N SHARD(0|1)"""
import sys, os; SH = int(sys.argv[2]); DVS = sys.argv[1]; sys.argv = ["ft_names80.py", DVS, "A3"]; os.environ.setdefault("OMP_NUM_THREADS", "2")
S = open("/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5/ft_names80.py").read(); exec(S[:S.index("def fit(L,tr,seed)")])
torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(14 / 48, DEV); O = f"{V}/runs/own_curve"; os.makedirs(O, exist_ok=True, mode=0o700); FR = list(K.loc[G_[:n1]].frame_id) + [K2.set_index("global_key").loc[g].frame_id for g in G_[n1:]]
BW = f"{B}/../blind_read/work"; BK = pd.read_csv(f"{BW}/key_map.csv"); sd = pd.read_csv(f"{BW}/side30.csv"); mx = list(mx); mc = list(mc); R = [np.array(e) for e in E]; z0 = lambda x: 0. if pd.isna(x) else float(x) / 90
for i, r in enumerate(sd.itertuples()):
    u, v2 = [np.load(f"{BW}/export/{g}.npz")["mask"] for g in BK[BK.idx == i].global_key]; e = np.where(u == v2, u, 0); bad = u != v2; q = s.iloc[ix[r.frame_id]]; w = vw.loc[r.frame_id]; right = int(q.side == "right")
    p = np.array(Image.open(f"{M}/v3/v4_teacher_v2/masks/{r.frame_id}.png")).astype(np.uint8); d, (iy, ixx) = edt(e == 0, return_indices=True); near = e[iy, ixx]; l = np.zeros_like(p); v = p > 0; l[v & (d <= 12)] = near[v & (d <= 12)]
    o = (e > 0) & ~v; far = edt(~v) > 6; l[o & far] = e[o & far]; l[o & ~far] = IGN; l[bad] = IGN; l[EDGE] = IGN; l[~AL[right][l]] = IGN
    mx.append(np.array(XR[ix[r.frame_id]])); mc.append([float(right), VIEWS.index(q.pred_view if q.pred_view in VIEWS else "Other"), z0(w.primary_angle), z0(w.secondary_angle)]); LC_.append(l); R.append(e); FR.append(r.frame_id)
mx = np.stack(mx); mc = np.array(mc, np.float32); N_ = len(mx); assert N_ == 110 == len(set(FR)) == len(LC_)
u = pd.read_csv("/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/private/mapping.csv", dtype=str).set_index("frame_id").StudyInstanceUID.loc[FR]
t = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/train_studies.parquet"); sc = next(c for c in t.columns if t[c].astype(str).isin(set(u)).any()) if t.index.astype(str).isin(set(u)).sum() == 0 else None
pm = (t.assign(k=t.index.astype(str)) if sc is None else t.assign(k=t[sc].astype(str))).drop_duplicates("k").set_index("k").canonical_patient_hash.astype(str); pat = np.array([pm.get(x, x) for x in u]); print("images", N_, "patients", len(set(pat)), "with patient key", int(u.isin(pm.index).sum()), flush=True)
g0 = np.random.default_rng(0); up = np.array(sorted(set(pat))); g0.shuffle(up); fo = {p: i % 5 for i, p in enumerate(up)}; fold = np.array([fo[p] for p in pat]); np.savez(f"{O}/meta.npz", fold=fold, pat=np.unique(pat, return_inverse=True)[1], side=mc[:, 0], ref=np.stack(R).astype(np.uint8), group=np.r_[np.zeros(n1), np.ones(n - n1), np.full(30, 2)])
def fit(tr, seed, steps=400, own=4):
    own = own if len(tr) else 0; torch.manual_seed(seed); g = np.random.default_rng(seed); m = Cond(ENC, None).to(DEV); m.load_state_dict(sd0); m.train(); em = Cond(ENC, None).to(DEV).eval(); em.load_state_dict(sd0); op = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(op, 1e-4, total_steps=steps, pct_start=.1)
    for st in range(steps):
        j = g.choice(nA, 8 - own, replace=False); k = g.choice(tr, own, replace=len(tr) < own) if own else []; xb = torch.from_numpy(np.stack([X[q] for q in j] + [mx[q] for q in k])).to(DEV)[:, None].float() / 255; yb = torch.from_numpy(np.stack([Y[q] for q in j] + [LC_[q] for q in k])).to(DEV).long(); cb = torch.from_numpy(np.stack([C[q] for q in j] + [mc[q] for q in k])).to(DEV); xb, yb, cb = augment(xb, yb, cb)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(xb, cb)
        loss = F.cross_entropy(lo, yb, weight=W, ignore_index=IGN) + dice(lo, yb); op.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); op.step(); sch.step()
        with torch.no_grad():
            for p, q in zip(em.state_dict().values(), m.state_dict().values()): p.lerp_(q, .01) if p.dtype.is_floating_point else p.copy_(q)
    return em
jobs = [(a_, f_, s_) for s_ in range(3) for f_ in range(5) for a_ in ("0", "11", "22", "44", "all", "heavy")]; T0 = time.time()
if SH == 0:
    m = Cond(ENC, None).to(DEV).eval(); m.load_state_dict(sd0); np.save(f"{O}/start.npy", np.stack([pred(m, slice(i, i + 1))[0] for i in range(N_)])); del m
for q, (a_, f_, s_) in enumerate(jobs):
    P_ = f"{O}/{a_}_f{f_}_s{s_}.npz"
    if q % 2 != SH or os.path.exists(P_): continue
    tr = np.flatnonzero(fold != f_); np.random.default_rng(100 * s_ + f_).shuffle(tr); te = np.flatnonzero(fold == f_); assert not set(pat[tr]) & set(pat[te]); tr = tr if a_ in ("all", "heavy") else tr[:int(a_)]
    m = fit(tr, s_, 1200, 6) if a_ == "heavy" else fit(tr, s_); z = evaluate(m)[0]; np.savez_compressed(P_, te=te, n=len(tr), pred=np.stack([pred(m, slice(i, i + 1))[0] for i in te]).astype(np.uint8), val=[float(z["macro17"]), float(z["branch"])]); print(q, a_, f_, s_, len(tr), "VAL", round(float(z["macro17"]), 4), round(float(z["branch"]), 4), round(time.time() - T0), "s", flush=True)
print("SHARD_DONE", flush=True)
