"""Semantics-engagement agreement diagnostic (review round 2, M3). numpy only.
Uses the same frozen item features and user profile as SPIRE (spire.py: frozen_features, state_profile):
  feature = [normalize(text), 0.5 * normalize(image) * image_mask];  profile = mean feature of the last 10 items.
For sampled training transitions it reports
  AUC_next_vs_random   : cos(profile, logged next item) vs cos(profile, uniformly random item)
  AUC_next_vs_nearmiss : cos(profile, logged next item) vs cos(profile, one of its 20 semantic neighbours)
  AUC_liked_vs_disliked: cos(profile, target) for 4-5 star vs 1-2 star targets
and the mean cosine of each group (the cosine imputation function clamps at 0).
python diagnose_agreement.py DATA.npz [...] --out analysis/agreement.json
"""
import argparse, json, os
import numpy as np


def auc(pos, neg):
    x = np.concatenate([pos, neg]); order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def nrm(m):
    n = np.linalg.norm(m, axis=-1, keepdims=True); return m / np.maximum(n, 1e-12)


ap = argparse.ArgumentParser(); ap.add_argument("data", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--max_trans", type=int, default=200000); ap.add_argument("--window", type=int, default=10)
ap.add_argument("--n_nbr", type=int, default=20)
a = ap.parse_args()
res = {}
for path in a.data:
    ds = os.path.basename(path).replace(".npz", "")
    z = np.load(path, allow_pickle=True)
    seqs, rats = list(z["seq_items"]), list(z["seq_rat"])
    t = nrm(z["text_emb"].astype(np.float32)); v = nrm(z["img_emb"].astype(np.float32)) * z["img_mask"].astype(np.float32)[:, None]
    f = np.concatenate([t, 0.5 * v], 1); f[0] = 0
    fn = nrm(f); n_items = f.shape[0] - 1
    rng = np.random.default_rng(0)
    P, T, R = [], [], []
    for s, r in zip(seqs, rats):
        s = np.asarray(s[:-2]); r = np.asarray(r[:-2])           # training part only (no valid/test leakage)
        for k in range(1, len(s)):
            P.append(s[max(0, k - a.window):k]); T.append(s[k]); R.append(r[k])
    idx = rng.permutation(len(T))[:a.max_trans]
    prof = nrm(np.stack([f[P[i]].mean(0) for i in idx]))
    tgt = np.array([T[i] for i in idx]); rat = np.array([R[i] for i in idx], dtype=float)
    rnd = rng.integers(1, n_items + 1, len(idx))
    # semantic neighbours of the sampled targets (same definition as spire.semantic_neighbors)
    ut, inv = np.unique(tgt, return_inverse=True); nb_of = np.zeros((len(ut), a.n_nbr), dtype=np.int64)
    for c in range(0, len(ut), 2048):
        sim = fn[ut[c:c + 2048]] @ fn.T; sim[:, 0] = -9; sim[np.arange(sim.shape[0]), ut[c:c + 2048]] = -9
        nb_of[c:c + 2048] = np.argpartition(-sim, a.n_nbr, 1)[:, :a.n_nbr]
    nb = nb_of[inv, rng.integers(0, a.n_nbr, len(idx))]
    c_t = (prof * fn[tgt]).sum(-1); c_r = (prof * fn[rnd]).sum(-1); c_n = (prof * fn[nb]).sum(-1)
    liked, disl = c_t[rat >= 4], c_t[rat <= 2]
    res[ds] = {"n_trans": int(len(idx)), "AUC_next_vs_random": auc(c_t, c_r), "AUC_next_vs_nearmiss": auc(c_t, c_n),
               "AUC_liked_vs_disliked": auc(liked, disl) if len(disl) > 50 else None, "n_liked": int(len(liked)), "n_disliked": int(len(disl)),
               "mean_cos_next": float(c_t.mean()), "mean_cos_nearmiss": float(c_n.mean()), "mean_cos_random": float(c_r.mean()),
               "mean_cos_liked": float(liked.mean()), "mean_cos_disliked": float(disl.mean()) if len(disl) else None}
    print(ds, json.dumps(res[ds], indent=1), flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
