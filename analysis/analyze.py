"""Aggregate SPIRE results: mean±std over seeds, paired Wilcoxon over users (ranks pooled
by averaging per-user NDCG across seeds), Holm correction. Writes markdown + LaTeX tables.
python analyze.py RESULTS_DIR [RESULTS_DIR ...] --out analysis/
"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

R = defaultdict(lambda: defaultdict(dict))   # R[ds][method][seed] = json
RK = defaultdict(lambda: defaultdict(dict))
for d in a.dirs:
    for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
        m = re.match(r"(.+)__(.+)__s(\d+)\.json$", os.path.basename(f))
        if not m: continue
        ds, meth, seed = m.group(1), m.group(2), int(m.group(3))
        R[ds][meth][seed] = json.load(open(f))
        rk = f.replace(".json", "_ranks.npy")
        if os.path.exists(rk): RK[ds][meth][seed] = np.load(rk)

METRICS = ["HR@10", "NDCG@10", "HR@20", "NDCG@20", "MRR", "SatNDCG@10", "LikedHR@10", "TailHR@10"]
MAIN = ["pop", "ease", "itemknn", "gru4rec", "sasrec", "sasrec_t", "sasrec_mm", "llmesr", "llmesr_mm", "sqn", "snqn", "sa2c", "spire", "spire_cosine"]
NICE = {"pop": "Pop", "ease": "EASE", "itemknn": "ItemKNN", "gru4rec": "GRU4Rec", "sasrec": "SASRec", "sasrec_t": "SASRec-T", "sasrec_mm": "SASRec-MM", "llmesr": "LLM-ESR", "llmesr_mm": "LLM-ESR-MM",
        "sqn": "SQN-MM", "snqn": "SNQN-MM", "sa2c": "SA2C-MM", "spire": "SPIRE",
        "spire_nopess": "w/o pessimism ($\\kappa{=}0$)", "spire_cosine": "cosine imputation", "spire_noactor": "w/o actor imputation ($\\rho{=}0$)",
        "spire_binary": "binary reward", "spire_noimg": "w/o image", "spire_notext": "w/o text", "sa2c_binary": "SA2C-MM, binary reward",
        "spire_placebo": "placebo (permuted semantics)", "llmesr_mm_sst": "LLM-ESR-MM + soft targets"}

# equal-budget tuning: for each tuned method pick, on seed-0 validation NDCG@10, the best of the default
# config and four one-at-a-time variants (lr 5e-4 / 2e-3, dropout 0.1 / 0.5); "<m>_tuned" then aliases
# all seeds of the winner. Selection never looks at test.
TUNED = ["sasrec_mm", "llmesr_mm", "sa2c", "spire_cosine"]
TUNE_TAGS = ["lr5e-4", "lr2e-3", "dr0.1", "dr0.5"]
def _valid0(j): return [vv for kk, vv in j["valid"].items() if float(kk) == float(j["eta"])][0]["NDCG@10"]
TUNE_SEL = {}
for ds in list(R):
    for m in TUNED:
        cands = [c for c in [m] + [f"{m}_{t}" for t in TUNE_TAGS] if 0 in R[ds].get(c, {})]
        if len(cands) < 2: continue
        win = max(cands, key=lambda c: _valid0(R[ds][c][0]))
        TUNE_SEL.setdefault(ds, {})[m] = {"winner": win, "valid_s0": {c: _valid0(R[ds][c][0]) for c in cands}}
        R[ds][m + "_tuned"] = R[ds][win]
        if win in RK[ds]: RK[ds][m + "_tuned"] = RK[ds][win]
TUNED_FAMILY = ["ease", "itemknn", "sasrec_mm_tuned", "llmesr_mm_tuned", "sa2c_tuned"]

def per_user_ndcg(r, k=10):
    return (r < k) / np.log2(r + 2)

def summary(ds, meth, metric, which="test"):
    v = [R[ds][meth][s][which][metric] for s in sorted(R[ds][meth])]
    return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)

lines = []; out_json = {}
for ds in sorted(R):
    out_json[ds] = {}
    lines.append(f"\n## {ds}\n")
    lines.append("| method | n | " + " | ".join(METRICS) + " | eta | best_ep | time(s) |")
    lines.append("|---" * (len(METRICS) + 5) + "|")
    for meth in sorted(R[ds], key=lambda x: (MAIN.index(x) if x in MAIN else 99, x)):
        cells = []; out_json[ds][meth] = {}
        for mt in METRICS:
            mu, sd, n = summary(ds, meth, mt); cells.append(f"{mu:.4f}±{sd:.4f}"); out_json[ds][meth][mt] = [mu, sd, n]
        etas = [R[ds][meth][s]["eta"] for s in R[ds][meth]]
        eps = [R[ds][meth][s]["best_ep"] for s in R[ds][meth]]
        tt = [R[ds][meth][s]["train_time_s"] for s in R[ds][meth]]
        lines.append(f"| {meth} | {n} | " + " | ".join(cells) + f" | {etas} | {eps} | {np.mean(tt):.0f} |")
    # seed-0 validation/test NDCG@10 per method (for the sensitivity table)
    def _valid(j): return [vv for kk, vv in j["valid"].items() if float(kk) == float(j["eta"])][0]["NDCG@10"]
    out_json[ds]["_seed0"] = {m: {"valid": _valid(R[ds][m][0]), "test": R[ds][m][0]["test"]["NDCG@10"]} for m in R[ds] if 0 in R[ds][m]}
    # significance: each SPIRE variant vs the eight baselines (one Holm family per variant)
    for anchor, key, fam in [("spire_cosine", "_tests", None), ("spire", "_tests_p", None), ("spire_cosine_tuned", "_tests_tuned", TUNED_FAMILY)]:
        if anchor not in RK[ds]: continue
        lines.append(f"\nPaired Wilcoxon (per-user NDCG@10 averaged over shared seeds), {anchor} vs baseline, Holm over the baselines:\n")
        ps = []
        for m in (fam if fam else [m for m in MAIN if m in RK[ds] and m not in ("spire", "spire_cosine")]):
            if m not in RK[ds]: continue
            seeds = sorted(set(RK[ds][anchor]) & set(RK[ds][m]))
            if not seeds: continue
            x = np.mean([per_user_ndcg(RK[ds][anchor][s]) for s in seeds], 0)
            y = np.mean([per_user_ndcg(RK[ds][m][s]) for s in seeds], 0)
            d = x - y
            try: p = wilcoxon(x, y, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
            except ValueError: p = 1.0
            rng = np.random.default_rng(0)
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]); ci = np.percentile(bs, [2.5, 97.5])
            ps.append([m, d.mean(), ci, p, len(seeds)])
        order = np.argsort([q[3] for q in ps]); mt_ = len(ps); prev = 0; adj = {}
        for rank, j in enumerate(order):
            pa = min(1.0, max(prev, (mt_ - rank) * ps[j][3])); adj[ps[j][0]] = pa; prev = pa
        for m, dm, ci, p, ns in ps:
            lines.append(f"- vs {m}: dNDCG@10={dm:+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] p={p:.2e} p_holm={adj[m]:.2e} seeds={ns}")
            out_json[ds].setdefault(key, {})[m] = {"delta": float(dm), "ci": [float(ci[0]), float(ci[1])], "p": float(p), "p_holm": float(adj[m]), "seeds": ns}
# direct paired contrasts (not part of the Holm family): critic vs no critic, imputation vs none
CONTRASTS = [("spire_cosine", "semsup_cosine"), ("spire", "semsup"), ("spire_cosine", "spire"), ("spire_nopess", "spire"),
             ("le_style", "sa2c"), ("spire_noactor", "sa2c"), ("spire_placebo", "sa2c"), ("const_neg", "sa2c"), ("sa2c", "sasrec_mm"),
             # review-round-2 controls
             ("spire_cosine", "spire_cosmean"), ("spire_cosmean", "spire_ensmatch"), ("spire_cosmean", "spire_placebo_cos"),
             ("spire_cosine", "spire_placebo_cos"), ("spire_placebo_cos", "sa2c"),
             ("spire_cosine", "sasrec_mm_ls0.2"), ("semsup_cosine", "sasrec_mm_ls0.2"), ("sasrec_mm_ls0.2", "sasrec_mm"),
             ("sasrec_mm_cl", "sasrec_mm"), ("sa2c_q", "sa2c"), ("le_style_q", "le_style"), ("spire_cosine", "sa2c_q"),
             # additivity: SPIRE soft targets on the LLM-ESR-MM backbone
             ("llmesr_mm_sst", "llmesr_mm"), ("spire_cosine", "llmesr_mm_sst"), ("semsup_cosine", "llmesr_mm_sst"),
             # equal-budget tuning: tuned SPIRE vs tuned baselines (seed-sign agreement)
             ("spire_cosine_tuned", "sasrec_mm_tuned"), ("spire_cosine_tuned", "llmesr_mm_tuned"), ("spire_cosine_tuned", "sa2c_tuned")]
# equivalence (TOST, paired over users) for pairs we claim are indistinguishable; margin = 2% of the reference mean
TOST = [("spire_cosine", "semsup_cosine"), ("spire_cosine", "spire_cosmean"), ("sa2c_q", "sa2c"), ("le_style_q", "le_style"), ("spire_cosine", "llmesr_mm_sst"), ("llmesr_mm_sst", "llmesr_mm")]
TOST_MARGIN = 0.02
for ds in sorted(R):
    lines.append(f"\n### Paired contrasts {ds} (per-user NDCG@10, shared seeds, unadjusted)\n")
    for x_, y_ in CONTRASTS:
        if x_ not in RK[ds] or y_ not in RK[ds]: continue
        seeds = sorted(set(RK[ds][x_]) & set(RK[ds][y_]))
        if not seeds: continue
        xx = np.mean([per_user_ndcg(RK[ds][x_][s]) for s in seeds], 0); yy = np.mean([per_user_ndcg(RK[ds][y_][s]) for s in seeds], 0)
        d = xx - yy
        try: p = wilcoxon(xx, yy, zero_method="wilcox").pvalue if np.any(d != 0) else 1.0
        except ValueError: p = 1.0
        rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]); ci = np.percentile(bs, [2.5, 97.5])
        # seed level: test NDCG@10 difference per shared seed, and whether all seeds agree in sign
        sd_d = [R[ds][x_][s]["test"]["NDCG@10"] - R[ds][y_][s]["test"]["NDCG@10"] for s in seeds]
        agree = bool(all(q > 0 for q in sd_d) or all(q < 0 for q in sd_d))
        lines.append(f"- {x_} - {y_}: dNDCG@10={d.mean():+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] p={p:.2e} seeds={len(seeds)} "
                     f"seed-deltas={[round(q, 5) for q in sd_d]} all-same-sign={agree}")
        out_json[ds].setdefault("_contrasts", {})[f"{x_}-{y_}"] = {"delta": float(d.mean()), "ci": [float(ci[0]), float(ci[1])], "p": float(p),
                                                                   "seeds": len(seeds), "seed_deltas": sd_d, "seed_sign_agree": agree}
    from scipy.stats import t as tdist
    lines.append(f"\n### TOST equivalence {ds} (paired over users, margin = {TOST_MARGIN:.0%} of reference mean)\n")
    for x_, y_ in TOST:
        if x_ not in RK[ds] or y_ not in RK[ds]: continue
        seeds = sorted(set(RK[ds][x_]) & set(RK[ds][y_]))
        if not seeds: continue
        xx = np.mean([per_user_ndcg(RK[ds][x_][s]) for s in seeds], 0); yy = np.mean([per_user_ndcg(RK[ds][y_][s]) for s in seeds], 0)
        d = xx - yy; n = len(d); se = d.std(ddof=1) / np.sqrt(n); eps = TOST_MARGIN * yy.mean()
        p_lo = 1 - tdist.cdf((d.mean() + eps) / se, n - 1); p_hi = tdist.cdf((d.mean() - eps) / se, n - 1); p_t = float(max(p_lo, p_hi))
        lines.append(f"- {x_} vs {y_}: d={d.mean():+.5f} margin=±{eps:.5f} 90%CI=[{d.mean() - 1.645 * se:+.5f},{d.mean() + 1.645 * se:+.5f}] p_TOST={p_t:.2e}")
        out_json[ds].setdefault("_tost", {})[f"{x_}-{y_}"] = {"delta": float(d.mean()), "margin": float(eps), "p": p_t,
                                                             "ci90": [float(d.mean() - 1.645 * se), float(d.mean() + 1.645 * se)]}
    # mean imputed reward per unlogged action (recorded from review round 2 on)
    for m in R[ds]:
        rm = [R[ds][m][s]["hist"][-1].get("rneg_mean") for s in R[ds][m] if R[ds][m][s].get("hist")]
        rm = [q for q in rm if q is not None]
        if rm: out_json[ds].setdefault("_rneg_mean", {})[m] = float(np.mean(rm))
out_json["_tune_selection"] = TUNE_SEL
stopped = [f"{ds}/{m}/s{sd}" for ds in R for m in R[ds] for sd in R[ds][m] if R[ds][m][sd]["cfg"].get("stopped_by_deadline")]
lines.append("\nRuns stopped by deadline: " + (", ".join(stopped) if stopped else "none"))
out_json["_stopped_by_deadline"] = stopped
open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines))
json.dump(out_json, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("\n".join(lines))
