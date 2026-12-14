"""LaTeX tables from analysis/summary.json. python make_tables.py analysis/summary.json paper/"""
import json, sys, os
S = json.load(open(sys.argv[1])); out = sys.argv[2]
DS = [("Musical_Instruments", "MI"), ("Industrial_and_Scientific", "IS"), ("Video_Games", "VG")]
BASE = ["pop", "ease", "itemknn", "gru4rec", "sasrec", "sasrec_t", "sasrec_mm", "llmesr", "llmesr_mm", "sqn", "snqn", "sa2c"]
OURS = ["spire", "spire_cosine"]
NICE = {"pop": "Pop", "ease": "EASE", "itemknn": "ItemKNN", "gru4rec": "GRU4Rec", "sasrec": "SASRec", "sasrec_t": "SASRec-T", "sasrec_mm": "SASRec-MM", "llmesr": "LLM-ESR", "llmesr_mm": "LLM-ESR-MM",
        "sqn": "SQN-MM", "snqn": "SNQN-MM", "sa2c": "SA2C-MM", "spire": "SPIRE-P (pre-specified)", "spire_cosine": "\\textbf{SPIRE}"}
M = ["HR@10", "NDCG@10", "HR@20", "NDCG@20"]
def v(ds, m, mt): return S[ds][m][mt][0] if ds in S and m in S[ds] else None

# ---------------- main table
L = ["\\begin{table*}[t]", "\\centering",
     "\\caption{Overall performance (full ranking over all items, test split, mean over three seeds). Best in bold, best baseline underlined. "
     "$\\dagger$: SPIRE is better than the method with Holm-adjusted $p<0.05$ (paired two-sided Wilcoxon over users on NDCG@10, twelve comparisons per dataset). Pop, EASE and ItemKNN are deterministic and run once; EASE's $\\lambda$ and ItemKNN's neighbourhood size and shrinkage are selected on validation. "
     "The last rows give relative improvements over the best baseline per column.}\\label{tab:main}",
     "\\setlength{\\tabcolsep}{3.2pt}", "\\begin{tabular}{l" + "cccc" * 3 + "}", "\\toprule",
     " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{short}}}" for _, short in DS) + "\\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}",
     "Method & " + " & ".join(["H@10 & N@10 & H@20 & N@20"] * 3) + "\\\\", "\\midrule"]
bestb = {(ds, mt): max((v(ds, m, mt), m) for m in BASE if v(ds, m, mt) is not None)[1] for ds, _ in DS for mt in M}
besto = {(ds, mt): max((v(ds, m, mt) or -1, m) for m in OURS)[1] for ds, _ in DS for mt in M}
for meth in BASE + OURS:
    if meth == "spire": L.append("\\midrule")
    row = [NICE[meth]]
    for ds, _ in DS:
        for mt in M:
            x = v(ds, meth, mt)
            if x is None: row.append("--"); continue
            c = f"{x:.4f}"
            if meth == bestb[(ds, mt)]: c = "\\underline{" + c + "}"
            if meth == besto[(ds, mt)]: c = "\\textbf{" + c + "}"
            if mt == "NDCG@10" and meth in BASE:
                t = S[ds].get("_tests", {}).get(meth)
                if t and t["p_holm"] < 0.05 and t["delta"] > 0: c += "$^\\dagger$"
            row.append(c)
    L.append(" & ".join(row) + "\\\\")
L.append("\\midrule")
for meth, lab in [("spire", "Impr.\\ SPIRE-P"), ("spire_cosine", "Impr.\\ SPIRE")]:
    row = [lab]
    for ds, _ in DS:
        for mt in M:
            b = v(ds, bestb[(ds, mt)], mt); x = v(ds, meth, mt)
            row.append("--" if x is None else f"{100 * (x / b - 1):+.1f}\\%")
    L.append(" & ".join(row) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
open(os.path.join(out, "tab_main.tex"), "w").write("\n".join(L))

# ---------------- beyond-accuracy
B = ["SatNDCG@10", "LikedHR@10", "TailHR@10"]
L = ["\\begin{table}[t]", "\\centering", "\\caption{Satisfaction-weighted NDCG@10, hit rate on liked targets (4--5 stars) and on long-tail targets (outside the 20\\% most popular training items); test split, mean over three seeds.}\\label{tab:beyond}",
     "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llccc}", "\\toprule", "Data & Method & Sat-N@10 & Liked-H@10 & Tail-H@10\\\\", "\\midrule"]
for i, (ds, short) in enumerate(DS):
    for j, meth in enumerate(["sasrec_mm", "llmesr_mm", "sa2c", "spire", "spire_cosine"]):
        if v(ds, meth, "SatNDCG@10") is None: continue
        nm = {"spire": "SPIRE-P", "spire_cosine": "SPIRE"}.get(meth, NICE[meth])
        L.append(f"{short if j == 0 else ''} & {nm} & " + " & ".join(f"{v(ds, meth, b):.4f}" for b in B) + "\\\\")
    if i < len(DS) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_beyond.tex"), "w").write("\n".join(L))

# ---------------- ablation: route x function
ROWS = [("Reference", None),
        ("sa2c", "SA2C-MM: no imputation ($\\tilde r\\equiv0$)"),
        ("Critic route only ($\\rho=0$)", None),
        ("le_style", "learned ensemble mean (LE-style)"),
        ("spire_noactor", "pessimistic ensemble ($\\kappa=1$)"),
        ("Critic and actor routes", None),
        ("const_neg", "constant $c=0.05$"),
        ("spire_placebo", "placebo: permuted semantics"),
        ("spire", "pessimistic ensemble ($\\kappa=1$) = SPIRE-P"),
        ("spire_nopess", "learned ensemble mean ($\\kappa=0$)"),
        ("spire_cosine", "similarity = \\textbf{SPIRE}"),
        ("Actor route only, no critic (supervised)", None),
        ("semsup", "Sup+Ens: ensemble mean"),
        ("semsup_cosine", "Sup+Sim: similarity"),
        ("Other ablations of SPIRE-P", None),
        ("spire_binary", "binary instead of rating reward"),
        ("sa2c_binary", "SA2C-MM with binary reward"),
        ("spire_noimg", "encoder without image"),
        ("spire_notext", "encoder without text")]
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Where and how imputed rewards enter learning. Test NDCG@10, mean $\\pm$ sample std over seeds; the number of seeds is given in parentheses when it is below three. Validation NDCG@10 ranks the imputation functions in the same order on every dataset.}\\label{tab:ablation}",
     "\\setlength{\\tabcolsep}{2pt}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lccc}", "\\toprule", "Variant & MI & IS & VG\\\\", "\\midrule"]
for key, lab in ROWS:
    if lab is None:
        L.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{key}}}}}\\\\"); continue
    row = ["\\quad " + lab]
    for ds, _ in DS:
        if ds in S and key in S[ds]:
            mu, sd, n = S[ds][key]["NDCG@10"]
            row.append(f"{mu:.4f}" + (f"$\\pm${sd:.4f}" if n > 1 else "") + (f" ({n})" if n < 3 else ""))
        else: row.append("--")
    L.append(" & ".join(row) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(out, "tab_ablation.tex"), "w").write("\n".join(L))

# ---------------- review-round-2 controls: equal imputed mass, non-RL regularisers, critic forced into ranking
CTRL = [("Reference", None),
        ("sasrec_mm", "SASRec-MM"),
        ("sa2c", "SA2C-MM ($\\eta$ chosen on validation)"),
        ("spire_cosine", "\\textbf{SPIRE} (similarity, $\\rho=0.1$)"),
        ("semsup_cosine", "Sup+Sim (no critic)"),
        ("Same mean imputed reward as SPIRE", None),
        ("spire_cosmean", "constant $=$ mean similarity"),
        ("spire_ensmatch", "learned ensemble, rescaled"),
        ("spire_placebo_cos", "similarity on permuted features"),
        ("Non-RL regularisers of SASRec-MM", None),
        ("sasrec_mm_ls0.05", "label smoothing $\\epsilon=0.05$"),
        ("sasrec_mm_ls0.1", "label smoothing $\\epsilon=0.1$"),
        ("sasrec_mm_ls0.2", "label smoothing $\\epsilon=0.2$"),
        ("sasrec_mm_cl", "contrastive (DuoRec-style)"),
        ("Critic forced into the ranking ($\\eta\\geq1$)", None),
        ("le_style_q", "critic-route imputation (LE-style)"),
        ("sa2c_q", "SA2C-MM"),
        ("Soft targets on the LLM-ESR-MM backbone", None),
        ("llmesr_mm", "LLM-ESR-MM"),
        ("llmesr_mm_sst", "LLM-ESR-MM + semantic soft targets")]
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Controls for the mechanism. Test NDCG@10, mean $\\pm$ sample std over three seeds. "
     "The equal-mass rows keep SPIRE's routes, sampler and weights and change only the imputed rewards, "
     "rescaled per batch to the mean similarity reward (0.61 on MI, 0.54 on IS and VG). "
     "The fourth block selects $\\eta\\in\\{1,2,4,8\\}$ on validation, so the critic always enters the ranking. The last block adds SPIRE's soft-target actor term (similarity, $\\rho=0.1$) to LLM-ESR-MM.}\\label{tab:controls}",
     "\\setlength{\\tabcolsep}{2pt}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lccc}", "\\toprule", "Variant & MI & IS & VG\\\\", "\\midrule"]
for key, lab in CTRL:
    if lab is None:
        L.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{key}}}}}\\\\"); continue
    row = ["\\quad " + lab]
    for ds, _ in DS:
        if ds in S and key in S[ds]:
            mu, sd, n = S[ds][key]["NDCG@10"]
            row.append(f"{mu:.4f}$\\pm${sd:.4f}" + (f" ({n})" if n < 3 else ""))
        else: row.append("--")
    L.append(" & ".join(row) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(out, "tab_controls.tex"), "w").write("\n".join(L))

# ---------------- semantics-engagement agreement diagnostic
AG = os.path.join(os.path.dirname(sys.argv[1]), "agreement.json")
if os.path.exists(AG):
    A = json.load(open(AG))
    L = ["\\begin{table}[t]", "\\centering",
         "\\caption{Agreement between semantic similarity and engagement on 200{,}000 sampled training transitions per dataset. "
         "AUC of the cosine between the user's profile (mean feature of the last ten items) and an item, for the item the user chose against "
         "a random item or one of its 20 semantic neighbours, and for liked (4--5 stars) against disliked (1--2 stars) chosen items. "
         "0.5 means no separation.}\\label{tab:agree}",
         "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lccc}", "\\toprule", " & MI & IS & VG\\\\", "\\midrule"]
    for k, lab in [("AUC_next_vs_random", "chosen vs random item"), ("AUC_next_vs_nearmiss", "chosen vs semantic neighbour"),
                   ("AUC_liked_vs_disliked", "liked vs disliked chosen item")]:
        L.append(lab + " & " + " & ".join(f"{A[ds][k]:.3f}" for ds, _ in DS) + "\\\\")
    L.append("\\midrule")
    for k, lab in [("mean_cos_next", "mean cosine: chosen item"), ("mean_cos_nearmiss", "mean cosine: neighbour"), ("mean_cos_random", "mean cosine: random item")]:
        L.append(lab + " & " + " & ".join(f"{A[ds][k]:.3f}" for ds, _ in DS) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(out, "tab_agree.tex"), "w").write("\n".join(L))

# ---------------- sensitivity (MI, seed 0)
ds = "Musical_Instruments"
SENS = [("$\\kappa$ (SPIRE-P)", [("spire_nopess", "0"), ("spire_kappa0.5", "0.5"), ("spire", "1"), ("spire_kappa2.0", "2"), ("spire_kappa4.0", "4")]),
        ("$\\lambda$ (SPIRE-P)", [("spire_lam0.5", "0.5"), ("spire", "1"), ("spire_lam2.0", "2")]),
        ("$\\rho$ (SPIRE-P)", [("spire_noactor", "0"), ("spire_rho0.05", "0.05"), ("spire", "0.1"), ("spire_rho0.3", "0.3")]),
        ("constant $c$", [("const_neg0.02", "0.02"), ("const_neg", "0.05"), ("const_neg0.1", "0.1"), ("const_neg0.2", "0.2")])]
def seed0(m, split):
    return S[ds].get("_seed0", {}).get(m, {}).get(split)
L = ["\\begin{table}[t]", "\\centering", "\\caption{Sensitivity on MI (seed 0): validation / test NDCG@10. Defaults: $\\kappa=1$, $\\lambda=1$, $\\rho=0.1$.}\\label{tab:sens}",
     "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{llcc}", "\\toprule", "Parameter & Value & Valid & Test\\\\", "\\midrule"]
for i, (name, vals) in enumerate(SENS):
    for j, (m, val) in enumerate(vals):
        a, b = seed0(m, "valid"), seed0(m, "test")
        if a is None: continue
        L.append(f"{name if j == 0 else ''} & {val} & {a:.4f} & {b:.4f}\\\\")
    if i < len(SENS) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_sens.tex"), "w").write("\n".join(L))

# ---------------- equal-budget tuning
CFG = {"": "default", "_lr5e-4": "lr $5{\\times}10^{-4}$", "_lr2e-3": "lr $2{\\times}10^{-3}$", "_dr0.1": "dropout 0.1", "_dr0.5": "dropout 0.5"}
TN = [("sasrec_mm", "SASRec-MM"), ("llmesr_mm", "LLM-ESR-MM"), ("sa2c", "SA2C-MM"), ("spire_cosine", "\\textbf{SPIRE}")]
TS = S.get("_tune_selection", {})
L = ["\\begin{table}[t]", "\\centering",
     "\\caption{Equal-budget tuning. Each method gets the same four one-at-a-time changes to the shared defaults (learning rate $5{\\times}10^{-4}$ or $2{\\times}10^{-3}$; dropout 0.1 or 0.5); "
     "the configuration with the best seed-0 validation NDCG@10 is kept and run on three seeds. Test NDCG@10, mean over three seeds. "
     "$\\dagger$: tuned SPIRE is better with Holm-adjusted $p<0.05$ (paired Wilcoxon over users; family: the three tuned baselines, EASE and ItemKNN).}\\label{tab:tuned}",
     "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{llccc}", "\\toprule", "Data & Method & Selected & Default & Tuned\\\\", "\\midrule"]
for i, (ds, short) in enumerate(DS):
    for j, (m, lab) in enumerate(TN):
        w = TS.get(ds, {}).get(m, {}).get("winner")
        if w is None: continue
        d0, t0 = v(ds, m, "NDCG@10"), v(ds, m + "_tuned", "NDCG@10")
        c = f"{t0:.4f}"
        if m != "spire_cosine":
            t = S[ds].get("_tests_tuned", {}).get(m + "_tuned")
            if t and t["p_holm"] < 0.05 and t["delta"] > 0: c += "$^\\dagger$"
        else: c = "\\textbf{" + c + "}"
        L.append(f"{short if j == 0 else ''} & {lab} & {CFG[w[len(m):]]} & {d0:.4f} & {c}\\\\")
    if i < len(DS) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_tuned.tex"), "w").write("\n".join(L))
print("tables written")
