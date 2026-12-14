"""Result charts from analysis/summary.json -> paper/figures/{main_bars,ablation_dots,sensitivity}.pdf"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1])); OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.6,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0})
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, BLUE_L, GRAY = "#257de0", "#9dc8f7", "#b4b4b4"
DS = [("Musical_Instruments", "Musical Instruments"), ("Industrial_and_Scientific", "Industrial & Scientific"), ("Video_Games", "Video Games")]
DSC = {"Musical_Instruments": "#257de0", "Industrial_and_Scientific": "#f47230", "Video_Games": "#00b894"}
DSM = {"Musical_Instruments": "o", "Industrial_and_Scientific": "s", "Video_Games": "D"}

def val(ds, m, mt="NDCG@10"):
    return S[ds][m][mt] if m in S.get(ds, {}) else None

# ---------------- Fig: main comparison, small multiples ----------------
METHODS = [("pop", "Pop"), ("ease", "EASE"), ("itemknn", "ItemKNN"), ("gru4rec", "GRU4Rec"), ("sasrec", "SASRec"), ("sasrec_t", "SASRec-T"), ("sasrec_mm", "SASRec-MM"), ("llmesr", "LLM-ESR"), ("llmesr_mm", "LLM-ESR-MM"),
           ("sqn", "SQN-MM"), ("snqn", "SNQN-MM"), ("sa2c", "SA2C-MM"), ("spire", "SPIRE-P"), ("spire_cosine", "SPIRE")]
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharey=True)
for ax, (ds, title) in zip(axes, DS):
    ys = np.arange(len(METHODS))[::-1]
    best_base = max(val(ds, m)[0] for m, _ in METHODS if m not in ("spire", "spire_cosine"))
    for y, (m, lab) in zip(ys, METHODS):
        mu, sd, n = val(ds, m)
        c = BLUE if m == "spire_cosine" else (BLUE_L if m == "spire" else GRAY)
        ax.barh(y, mu, height=0.68, color=c, edgecolor="white", linewidth=0.8)
        if n > 1: ax.errorbar(mu, y, xerr=sd, color=INK, lw=0.7, capsize=1.6, capthick=0.7)
        if m in ("spire", "spire_cosine", "sa2c", "llmesr_mm"):
            ax.text(mu + 0.0012 * (best_base / 0.03), y, f"{mu:.4f}", va="center", fontsize=5.6, color=INK)
    ax.axvline(best_base, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_title(title, fontsize=7.2, color=INK, pad=4)
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in METHODS])
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.set_xlabel("NDCG@10 (test)")
    ax.set_xlim(0, max(val(ds, "spire_cosine")[0], best_base) * 1.22)
for lab in axes[0].get_yticklabels():
    if lab.get_text() in ("SPIRE", "SPIRE-P"): lab.set_color(INK); lab.set_fontweight("bold")
fig.text(0.995, 0.005, "bars: mean of 3 seeds; whiskers: ±1 s.d.; dashed line: best baseline", ha="right", va="bottom", fontsize=5.4, color=INK2)
plt.tight_layout(w_pad=1.0, rect=(0, 0.03, 1, 1))
plt.savefig(os.path.join(OUT, "main_bars.pdf")); plt.savefig(os.path.join(OUT, "main_bars.png"), dpi=200); plt.close()

# ---------------- Fig: ablation dot plot (% change vs SA2C-MM) ----------------
GROUPS = [("Critic route only", [("le_style", "learned mean (LE-style)"), ("spire_noactor", "pessimistic ensemble")]),
          ("Critic + actor routes", [("const_neg", "constant reward"), ("spire_placebo", "placebo semantics"), ("spire", "pessimistic ens. (SPIRE-P)"),
                                     ("spire_nopess", "learned mean"), ("spire_cosine", "similarity (SPIRE)")]),
          ("Actor route only (no critic)", [("semsup", "Sup+Ens: learned mean"), ("semsup_cosine", "Sup+Sim: similarity")])]
rows = []
for g, items in GROUPS:
    rows.append(("__g", g))
    rows += items
fig, ax = plt.subplots(figsize=(3.5, 3.3))
y = len(rows) - 1; yt, yl = [], []
for key, lab in rows:
    if key == "__g":
        ax.text(-0.02, y, lab, fontsize=6.3, weight="bold", color=INK, va="center", ha="right", transform=ax.get_yaxis_transform())
        y -= 1; continue
    for k, (ds, _) in enumerate(DS):
        v = val(ds, key); b = val(ds, "sa2c")
        if v is None: continue
        rel = 100 * (v[0] / b[0] - 1)
        ax.plot(rel, y + (k - 1) * 0.18, marker=DSM[ds], ms=4.2, color=DSC[ds], mec="white", mew=0.6, ls="none",
                label=dict(DS)[ds] if (key == "le_style") else None, zorder=3)
        if v[2] < 3:
            ax.plot(rel, y + (k - 1) * 0.18, marker=DSM[ds], ms=4.2, mfc="white", mec=DSC[ds], mew=0.9, ls="none", zorder=4)
    yt.append(y); yl.append(lab); y -= 1
ax.axvline(0, color=INK2, lw=0.7)
ax.text(0.3, -0.55, "0 = SA2C-MM", fontsize=5.2, color=INK2, va="center")
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.2)
ax.set_xlabel("NDCG@10 change vs SA2C-MM (%)")
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.set_xlim(-3.5, 17.5); ax.set_ylim(-0.7, len(rows) - 0.3)
leg = ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3, fontsize=5.6, frameon=False, handletextpad=0.2, columnspacing=0.8)
if any(val(ds, k) and val(ds, k)[2] < 3 for ds, _ in DS for _, it in GROUPS for k, _ in it):
    ax.text(17.3, -0.55, "hollow: fewer than 3 seeds", fontsize=5.0, color=INK2, ha="right", va="center")
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, "ablation_dots.pdf")); plt.savefig(os.path.join(OUT, "ablation_dots.png"), dpi=200); plt.close()

# ---------------- Fig: sensitivity (MI, seed 0) ----------------
ds = "Musical_Instruments"; s0 = S[ds]["_seed0"]
PANELS = [("$\\kappa$ (pessimism)", [("spire_nopess", 0), ("spire_kappa0.5", 0.5), ("spire", 1), ("spire_kappa2.0", 2), ("spire_kappa4.0", 4)], 1),
          ("$\\lambda$ (reward scale)", [("spire_lam0.5", 0.5), ("spire", 1), ("spire_lam2.0", 2)], 1),
          ("$\\rho$ (actor-term weight)", [("spire_noactor", 0), ("spire_rho0.05", 0.05), ("spire", 0.1), ("spire_rho0.3", 0.3)], 0.1),
          ("constant reward $c$", [("const_neg0.02", 0.02), ("const_neg", 0.05), ("const_neg0.1", 0.1), ("const_neg0.2", 0.2)], None)]
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.75))
lo = min(min(s0[m]["test"] for m, _ in p) for _, p, _ in PANELS if all(m in s0 for m, _ in p))
hi = max(max(s0[m]["valid"] for m, _ in p) for _, p, _ in PANELS if all(m in s0 for m, _ in p))
for ax, (title, pts, default) in zip(axes, PANELS):
    pts = [(m, x) for m, x in pts if m in s0]
    xs = [x for _, x in pts]
    for split, c, mk in [("valid", INK2, "o"), ("test", BLUE, "s")]:
        ys = [s0[m][split] for m, _ in pts]
        ax.plot(xs, ys, color=c, lw=1.4, marker=mk, ms=3.6, mec="white", mew=0.5, label="validation" if split == "valid" else "test")
    if default is not None: ax.axvline(default, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_title(title, fontsize=6.8, color=INK, pad=3)
    ax.set_ylim(lo - 0.0012, hi + 0.0012); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=5.8)
    if ax is not axes[0]: ax.set_yticklabels([])
axes[0].set_ylabel("NDCG@10 (MI, seed 0)", fontsize=6.0)
axes[0].legend(fontsize=5.6, frameon=False, loc="lower right", handlelength=1.4)
fig.text(0.995, 0.01, "dashed line: default value", ha="right", fontsize=5.2, color=INK2)
plt.tight_layout(w_pad=0.6, rect=(0, 0.04, 1, 1))
plt.savefig(os.path.join(OUT, "sensitivity.pdf")); plt.savefig(os.path.join(OUT, "sensitivity.png"), dpi=200); plt.close()
# ---------------- Fig: actor-term weight rho for SPIRE (similarity), 3 datasets x 3 seeds ----------------
RHO = [("spire_cosine_rho0.05", 0.05), ("spire_cosine", 0.1), ("spire_cosine_rho0.3", 0.3), ("spire_cosine_rho0.5", 0.5), ("spire_cosine_rho1.0", 1.0)]
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for k, (ds, title) in enumerate(DS):
    pts = [(x, val(ds, m)) for m, x in RHO if val(ds, m)]
    b = val(ds, "sa2c")[0]
    xs = np.array([x for x, _ in pts]); ys = np.array([100 * (v[0] / b - 1) for _, v in pts]); es = np.array([100 * v[1] / b for _, v in pts])
    ax.errorbar(xs, ys, yerr=es, color=DSC[ds], lw=1.4, marker=DSM[ds], ms=3.8, mec="white", mew=0.5, capsize=1.5, label=title)
ax.axhline(0, color=INK2, lw=0.7); ax.axvline(0.1, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.text(1.02, 0.6, "SA2C-MM", fontsize=5.4, color=INK2, va="bottom", ha="right")
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.3, 0.5, 1.0]); ax.set_xticklabels(["0.05", "0.1", "0.3", "0.5", "1"])
ax.minorticks_off()
ax.set_xlabel("$\\rho$ (weight of the imputed-reward actor term)"); ax.set_ylabel("NDCG@10 change vs SA2C-MM (%)")
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(fontsize=5.6, frameon=False, loc="lower left", handlelength=1.6)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, "rho_curve.pdf")); plt.savefig(os.path.join(OUT, "rho_curve.png"), dpi=200); plt.close()
print("figures written")
