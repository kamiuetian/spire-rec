"""Bootstrap CIs (over users) for the liked / disliked HR@10 gain of SPIRE over SA2C-MM, using per-user test ranks
averaged over the seeds both methods share. python code/hr_ci.py results/ analysis/hr_ci.json"""
import glob, json, os, sys
import numpy as np
res_dir, out = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
def ranks(ds, m):
    d = {}
    for f in glob.glob(f"{res_dir}/**/{ds}__{m}__s*_ranks.npy", recursive=True):
        d[int(f.rsplit("__s", 1)[1].split("_")[0])] = np.load(f)
    return d
rng = np.random.default_rng(0); O = {}
for ds in ["Musical_Instruments", "Industrial_and_Scientific", "Video_Games"]:
    rt = np.load(os.path.join(HERE, "..", "analysis", f"test_ratings_{ds}.npy"))
    a, b = ranks(ds, "spire_cosine"), ranks(ds, "sa2c"); sh = sorted(set(a) & set(b))
    ha = np.mean([a[s] < 10 for s in sh], 0); hb = np.mean([b[s] < 10 for s in sh], 0)
    O[ds] = {"seeds": len(sh)}
    for name, msk in [("liked", rt >= 4), ("disliked", rt <= 2)]:
        x, y = ha[msk], hb[msk]; n = len(x)
        bs = [(x[i].mean() - y[i].mean()) for i in (rng.integers(0, n, n) for _ in range(2000))]
        O[ds][name] = {"n": int(n), "spire": float(x.mean()), "sa2c": float(y.mean()), "delta": float(x.mean() - y.mean()),
                       "rel": float(x.mean() / y.mean() - 1), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    print(ds, json.dumps(O[ds]))
json.dump(O, open(out, "w"), indent=1)
