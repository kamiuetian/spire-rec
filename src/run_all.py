"""Run a list of experiments on one dataset. Usage:
python run_all.py --data X.npz --out results/ --suite main --seeds 0 1 2 [--quick]
"""
import argparse, json, os, sys, time, traceback
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spire import run, DEFAULT

SUITES = {
    # main comparison
    "main": [
        ("pop", dict(method="pop")),
        ("gru4rec", dict(method="gru4rec")),
        ("sasrec", dict(method="sasrec")),
        ("sasrec_t", dict(method="sasrec_t")),
        ("sasrec_mm", dict(method="sasrec_mm")),
        ("sqn", dict(method="sqn")),
        ("snqn", dict(method="snqn")),
        ("sa2c", dict(method="sa2c")),
        ("spire", dict(method="spire")),
    ],
    # ablations of SPIRE
    "ablation": [
        ("spire_nopess", dict(method="spire", kappa=0.0)),
        ("spire_cosine", dict(method="spire", impute="cosine")),
        ("spire_noactor", dict(method="spire", rho=0.0)),
        ("spire_binary", dict(method="spire", reward="binary")),
        ("spire_noimg", dict(method="spire", no_img=True)),
        ("spire_notext", dict(method="spire", no_text=True)),
        ("sa2c_binary", dict(method="sa2c", reward="binary")),
        ("spire_placebo", dict(method="spire", placebo=True)),
        ("le_style", dict(method="spire", kappa=0.0, rho=0.0)),
        ("const_neg", dict(method="spire", impute="const", const_r=0.05)),
    ],
    # sensitivity
    "sens": [(f"spire_kappa{k}", dict(method="spire", kappa=k)) for k in (0.5, 2.0, 4.0)]
           + [(f"spire_lam{l}", dict(method="spire", lam=l)) for l in (0.5, 2.0)]
           + [(f"spire_rho{r}", dict(method="spire", rho=r)) for r in (0.05, 0.3)]
           + [(f"const_neg{c}", dict(method="spire", impute="const", const_r=c)) for c in (0.02, 0.1, 0.2)],
    # decisive controls (added after the first full run)
    "controls_sup": [
        ("semsup_cosine", dict(method="semsup", impute="cosine")),
        ("semsup", dict(method="semsup")),
    ],
    "controls_cos": [("spire_cosine", dict(method="spire", impute="cosine"))],
    # extra seeds for the ablations that support claims (added 2026-12-11)
    "abl_key": [
        ("le_style", dict(method="spire", kappa=0.0, rho=0.0)),
        ("const_neg", dict(method="spire", impute="const", const_r=0.05)),
        ("spire_placebo", dict(method="spire", placebo=True)),
        ("spire_nopess", dict(method="spire", kappa=0.0)),
    ],
    "abl_key3": [
        ("le_style", dict(method="spire", kappa=0.0, rho=0.0)),
        ("const_neg", dict(method="spire", impute="const", const_r=0.05)),
        ("spire_placebo", dict(method="spire", placebo=True)),
    ],
    "abl_nopess": [("spire_nopess", dict(method="spire", kappa=0.0))],
    # reviewer-requested controls (added 2026-12-11, round 2)
    "rev_match": [
        ("spire_cosmean", dict(method="spire", impute="cosmean")),
        ("spire_ensmatch", dict(method="spire", impute="ens_matched")),
        ("spire_placebo_cos", dict(method="spire", impute="cosine", placebo=True)),
    ],
    "rev_sup": [(f"sasrec_mm_ls{e}", dict(method="sasrec_mm", ls=e)) for e in (0.05, 0.1, 0.2)]
               + [("sasrec_mm_cl", dict(method="sasrec_mm", cl=0.1))],
    "rev_critic": [
        ("le_style_q", dict(method="spire", kappa=0.0, rho=0.0, eta_grid=[1.0, 2.0, 4.0, 8.0])),
        ("sa2c_q", dict(method="sa2c", eta_grid=[1.0, 2.0, 4.0, 8.0])),
    ],
    "abl_minor": [
        ("spire_noactor", dict(method="spire", rho=0.0)),
        ("spire_binary", dict(method="spire", reward="binary")),
        ("sa2c_binary", dict(method="sa2c", reward="binary")),
        ("spire_noimg", dict(method="spire", no_img=True)),
        ("spire_notext", dict(method="spire", no_text=True)),
    ],
    "abl_is": [("le_style", dict(method="spire", kappa=0.0, rho=0.0)), ("const_neg", dict(method="spire", impute="const", const_r=0.05))],
    # dose-response of the actor-route weight for SPIRE (cosine), all datasets, 3 seeds (added 2026-12-11)
    "llmesr": [("llmesr", dict(method="llmesr")), ("llmesr_mm", dict(method="llmesr", esr_feats="mm")), ("llmesr_mm_sst", dict(method="llmesr", esr_feats="mm", esr_sst=True, impute="cosine"))],
    "rho_cos": [(f"spire_cosine_rho{r}", dict(method="spire", impute="cosine", rho=r)) for r in (0.05, 0.3, 0.5, 1.0)],
    # simple non-neural baselines (deterministic; hyperparameters selected on validation inside the run)
    "simple": [("ease", dict(method="ease")), ("itemknn", dict(method="itemknn"))],
    # equal-budget tuning of SPIRE and the strongest baselines (added 2026-12-13): one-at-a-time lr / dropout
    "tune": [(f"{m}_{tag}", dict(base, **chg)) for m, base in [("sasrec_mm", dict(method="sasrec_mm")),
                                                                ("llmesr_mm", dict(method="llmesr", esr_feats="mm")),
                                                                ("sa2c", dict(method="sa2c")),
                                                                ("spire_cosine", dict(method="spire", impute="cosine"))]
             for tag, chg in [("lr5e-4", dict(lr=5e-4)), ("lr2e-3", dict(lr=2e-3)), ("dr0.1", dict(drop=0.1)), ("dr0.5", dict(drop=0.5))]],
    "smoke": [("sasrec_mm", dict(method="sasrec_mm")), ("sa2c", dict(method="sa2c")), ("spire", dict(method="spire"))],
    # second review round (2026-12-14)
    # E1: label smoothing past the old grid edge, and where the soft-target mass goes (near-misses only / uniform only)
    "rv_ls": [(f"sasrec_mm_ls{e}", dict(method="sasrec_mm", ls=e)) for e in (0.3, 0.45, 0.6)],
    "rv_mass": [("semsup_cosine_nearonly", dict(method="semsup", impute="cosine", neg_u=0, neg_s=16, rmean="auto")),
                ("semsup_cosine_unionly", dict(method="semsup", impute="cosine", neg_u=16, neg_s=0, rmean="auto"))],
    # E2: where the similarities come from: one modality only, or collaborative (SVD) vectors with no content
    "rv_feats": [(f"semsup_cosine_{k}", dict(method="semsup", impute="cosine", sem_feats=k, rmean="auto")) for k in ("text", "img", "cf")],
    # E3: extra seeds for the equivalence pairs and the main comparison
    "rv_seeds": [("sasrec_mm", dict(method="sasrec_mm")), ("sa2c", dict(method="sa2c")),
                 ("spire_cosine", dict(method="spire", impute="cosine")), ("semsup_cosine", dict(method="semsup", impute="cosine")),
                 ("spire_cosmean", dict(method="spire", impute="cosmean")),
                 ("llmesr_mm", dict(method="llmesr", esr_feats="mm")),
                 ("llmesr_mm_sst", dict(method="llmesr", esr_feats="mm", esr_sst=True, impute="cosine"))],
    "rv_spirep": [("spire", dict(method="spire"))],
    # E4: soft-target weight on the LLM-ESR backbone
    "rv_esrrho": [(f"llmesr_mm_sst_rho{r}", dict(method="llmesr", esr_feats="mm", esr_sst=True, impute="cosine", rho=r)) for r in (0.05, 0.2)],
    # third review round (2026-12-16)
    # R1: similarity rewards in the critic only (same mass as SPIRE); critic without bootstrapping unlogged actions
    "rv3_critic": [("spire_cosine_crit", dict(method="spire", impute="cosine", rho=0.0)),
                   ("spire_cosine_nb", dict(method="spire", impute="cosine", neg_boot=False)),
                   ("spire_cosine_crit_nb", dict(method="spire", impute="cosine", rho=0.0, neg_boot=False))],
    # R3: SimRec (Brody & Lagziel, 2024) on the SASRec-MM backbone, lambda selected on validation
    "rv3_simrec": [(f"simrec_l{l}", dict(method="simrec", sem_feats="text", simrec_lam=l)) for l in (0.3, 0.6)],
    # R4/R5: near-miss pools from the taxonomy only, or from behavioural (ItemKNN) neighbours; text similarity, same mass
    "rv3_nbr": [("semsup_cosine_cat", dict(method="semsup", impute="cosine", sem_feats="text", nbr_src="category", rmean="auto")),
                ("semsup_cosine_knn", dict(method="semsup", impute="cosine", sem_feats="text", nbr_src="itemknn", rmean="auto"))],
    # R7: label smoothing on the dropout that validation prefers, and the soft targets at the same dropout
    "rv3_ls": [(f"sasrec_mm_dr0.1_ls{e}", dict(method="sasrec_mm", drop=0.1, ls=e)) for e in (0.2, 0.3)]
              + [("semsup_cosine_dr0.1", dict(method="semsup", impute="cosine", drop=0.1))],
    # R6: smaller soft-target weights on LLM-ESR-MM
    "rv3_esrrho": [(f"llmesr_mm_sst_rho{r}", dict(method="llmesr", esr_feats="mm", esr_sst=True, impute="cosine", rho=r)) for r in (0.01, 0.025)],
}
SUITES["rev_all"] = SUITES["rev_match"] + SUITES["rev_sup"] + SUITES["rev_critic"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="main"); ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--override", default="{}")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = os.path.basename(a.data).replace(".npz", "")
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, f"log_{ds}_{a.suite}.txt"), "a")
    def log(*m):
        s = " ".join(str(x) for x in m); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    names = []
    for suite in a.suite.split(","):
        names += SUITES[suite]
    for seed in a.seeds:
        for name, over in names:
            if a.only and name not in a.only: continue
            ov = json.loads(a.override)
            while isinstance(ov, str): ov = json.loads(ov)
            cfg = dict(DEFAULT); cfg.update(over); cfg.update(ov)
            cfg["seed"] = seed; cfg["name"] = f"{ds}__{name}__s{seed}"; cfg["dataset"] = ds
            if a.quick: cfg.update(epochs=2, eval_every=1, rm_epochs=1)
            if time.time() > float(os.environ.get("SPIRE_DEADLINE", "1e18")) - 1500:
                log("deadline: skipping", cfg["name"]); continue
            if os.path.exists(os.path.join(a.out, cfg["name"] + ".json")):
                log("skip", cfg["name"]); continue
            log(f"=== {cfg['name']} ({time.strftime('%H:%M:%S')})")
            try:
                run(cfg, a.data, a.out, dev, log)
            except Exception as e:
                log("FAILED", cfg["name"], repr(e)); log(traceback.format_exc())
            if dev == "cuda": torch.cuda.empty_cache()
    log("ALL DONE")
