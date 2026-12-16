# SPIRE: semantic soft targets for offline RL recommenders

Code, run results and analysis scripts for the paper

> M. Kamran, M. Maqsood and M. A. Ghazanfar, **Where Should LLM and CLIP Semantics Enter Offline RL Recommenders? Semantic Soft Targets, Not the Critic**, submitted to IEEE Access.

All methods in the paper (SPIRE, SPIRE-P, the ablations and controls, and the twelve baselines: Pop, EASE, ItemKNN, GRU4Rec, SASRec, SASRec-T, SASRec-MM, SQN, SNQN, SA2C, LLM-ESR and LLM-ESR-MM) are implemented in one file, `src/spire.py`.

## Layout

| Path | Contents |
|---|---|
| `src/spire.py` | data loading, models, training and full-ranking evaluation for every method |
| `src/run_all.py` | runs a named suite of experiments (`--suite`) for given seeds on one dataset |
| `data_prep/fetch.py` | stage 1: downloads Amazon Reviews 2023 (5-core), builds leave-one-out sequences, item text and product images |
| `data_prep/encode.py` | stage 2: Qwen3-Embedding-0.6B text embeddings and CLIP ViT-B/16 image embeddings |
| `analysis/analyze.py` | aggregates runs; Holm-corrected paired Wilcoxon tests, seed-sign agreement, TOST equivalence, tuning selection |
| `analysis/make_tables.py`, `analysis/make_figs.py` | LaTeX tables and figures of the paper from `summary.json` |
| `analysis/diagnose_agreement.py` | training-free semantics–engagement agreement diagnostic (Table on agreement AUCs) |
| `results/` | one JSON per run (`<Dataset>__<run>__s<seed>.json`): config, validation and test metrics, training curve |
| `summary/` | the `summary.json`/`summary.md` used for the paper, the agreement results and the tuning selection |

Per-user test ranks (`*_ranks.npy`, needed for the significance tests) are too large for the repository and are attached to the GitHub release as `ranks.zip` (direct download: <https://github.com/kamiuetian/spire-rec/releases/download/v2.0/ranks.zip>, 83 MB, the 568 runs up to the second revision round) and `ranks_rv3.zip` (<https://github.com/kamiuetian/spire-rec/releases/download/v2.0/ranks_rv3.zip>, 16 MB, the 108 third-round runs in `results/spire-rv3-*`); unzip both over `results/`. Release v1.0 holds the ranks of the first submission.

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
```

The experiments ran on Kaggle GPUs with PyTorch 2.8; any CUDA GPU works, and the code falls back to CPU.

## Data

The scripts in `data_prep/` were written as Kaggle kernels and use `/kaggle/working` (output) and `/kaggle/input` (input); change these paths to run elsewhere.

```bash
python data_prep/fetch.py     # -> <Dataset>_raw.npz  (Musical_Instruments, Industrial_and_Scientific, Video_Games)
python data_prep/encode.py    # -> <Dataset>.npz      (sequences, ratings, timestamps, text_emb, img_emb, img_mask)
```

Source: Amazon Reviews 2023 (McAuley Lab), <https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023>.

## Running experiments

```bash
# main comparison, three seeds
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite main,llmesr,controls_cos --seeds 0 1 2
# simple baselines (deterministic)
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite simple --seeds 0
# revision: seeds 3-5 for the main comparison and equivalence pairs, SPIRE-P seed 3
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite rv_seeds,rv_spirep --seeds 3
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite rv_seeds --seeds 4 5
# revision controls: label smoothing up to 0.6, near-miss vs uniform mass, text/image/collaborative neighbours, LLM-ESR soft-target weight
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite rv_ls,rv_mass,rv_feats,rv_esrrho --seeds 0 1 2
# third-round controls: similarity rewards in the critic (with/without bootstrapping unlogged actions), SimRec,
# category / ItemKNN near-misses, label smoothing at dropout 0.1, LLM-ESR soft-target weight 0.01/0.025
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite rv3_critic,rv3_simrec,rv3_nbr,rv3_ls,rv3_esrrho --seeds 0 1 2
# ablations, sensitivity, equal-budget tuning sweep
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite ablation,sens --seeds 0 1 2
python src/run_all.py --data Musical_Instruments.npz --out results/ --suite tune --seeds 0
# quick smoke test (2 epochs)
python src/run_all.py --data Musical_Instruments.npz --out tmp/ --suite smoke --quick
```

Run names map to the paper as follows: `spire_cosine` = SPIRE, `spire` = SPIRE-P (pre-specified ensemble imputation), `semsup_cosine` = Sup+Sim (SASRec-MM with the semantic soft-target term, no critic), `spire_cosmean` = SPIRE with a constant equal to the mean similarity, `llmesr_mm` = LLM-ESR-MM, `llmesr_mm_sst` = LLM-ESR-MM with soft targets, `sa2c` = SA2C-MM, `sasrec_mm` = SASRec-MM. The `semsup_cosine_nearonly`/`_unionly` and `semsup_cosine_text`/`_img`/`_cf` runs are the mass and neighbour-space controls, `sasrec_mm_ls<eps>` is label smoothing. Third round: `spire_cosine_crit` puts the similarity rewards in the critic only (ρ = 0), `spire_cosine_crit_nb` and `spire_cosine_nb` treat unlogged actions as one-step outcomes (`neg_boot=False`, no bootstrapping from the current state), `simrec_l<lambda>` is SimRec, `semsup_cosine_cat`/`_knn` take the near-misses from the target's category or its ItemKNN neighbours (category codes in `src/cats_*.npy`), `sasrec_mm_dr0.1_ls<eps>` and `semsup_cosine_dr0.1` compare label smoothing and soft targets at dropout 0.1, and `llmesr_mm_sst_rho<rho>` extends the LLM-ESR soft-target weight grid. `analysis/test_ratings_*.npy` hold the rating of every test target (used for Liked/Disliked-HR) and `analysis/hr_ci.py` bootstraps the liked/disliked hit-rate gains. All suites are listed in `SUITES` at the top of `src/run_all.py`; default hyperparameters are in `DEFAULT` at the end of `src/spire.py`. Existing result files are skipped, so an interrupted suite can be resumed.

## Reproducing the tables and figures

```bash
python analysis/analyze.py results/*/ --out summary/
python analysis/make_tables.py summary/summary.json tables/
python analysis/make_figs.py summary/summary.json figures/
python analysis/diagnose_agreement.py Musical_Instruments.npz Industrial_and_Scientific.npz Video_Games.npz --out summary/agreement.json
```

`results/` in this repository contains every run reported in the paper, so the first three commands reproduce the paper's numbers without retraining (unzip `ranks.zip` and `ranks_rv3.zip` first for the significance tests).

## License

MIT, see `LICENSE`.
