"""prereg_curve210.md. python curve210.py cuda:N SHARD NSHARDS [--smoke]"""
import sys; SH_, NS_ = int(sys.argv[2]), int(sys.argv[3]); sys.argv = [sys.argv[0], sys.argv[1]] + [x for x in sys.argv if x == "--smoke"]
S7 = open("/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5/names210.py").read(); exec(S7[:S7.index("f3 = np.empty")].replace("runs/names210", "runs/curve210"))
allpat = np.r_[pat, p3]; grp4 = np.r_[np.zeros(n1), np.ones(n - n1), np.full(30, 2), np.full(100, 3)].astype(int); fd = np.empty(210, int); g_ = np.random.default_rng(1); c0 = 0
for b_ in range(4):
    j = g_.permutation(np.flatnonzero(grp4 == b_)); fd[j] = (np.arange(len(j)) + c0) % 5; c0 += len(j)
if SH_ == 0: np.savez(f"{O}/meta210.npz", fold=fd, group=grp4, ref=np.stack(R).astype(np.uint8), side=mc[:, 0])
T0 = time.time(); jobs = [(s_, f_, k_) for s_ in range(1 if SMK else 3) for f_ in range(5) for k_ in (0, 21, 42, 84, 168)]
for q_, (s_, f_, k_) in enumerate(jobs):
    P_ = f"{O}/n{k_}_f{f_}_s{s_}.npz"
    if q_ % NS_ != SH_ or os.path.exists(P_): continue
    tr = np.flatnonzero(fd != f_); np.random.default_rng(100 * s_ + f_).shuffle(tr); te = np.flatnonzero(fd == f_); assert len(tr) == 168 and not set(allpat[tr]) & set(allpat[te]); tr = tr[:k_]
    m = fit(tr, s_, 3 if SMK else 400); z = evaluate(m)[0]; np.savez_compressed(P_, te=te, pred=np.stack([pred(m, slice(i, i + 1))[0] for i in te]).astype(np.uint8), val=[float(z["macro17"]), float(z["branch"])]); del m; print(q_, k_, f_, s_, round(float(z["macro17"]), 4), round(float(z["branch"]), 4), round(time.time() - T0), "s", flush=True)
print("SHARD_DONE", flush=True)
