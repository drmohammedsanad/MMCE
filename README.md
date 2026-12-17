# Counterfactual explanations under model multiplicity

Code for the paper "Counterfactual explanations of recommendations under model multiplicity" (under review).

The scripts train ALS and iALS recommenders under three sources of multiplicity (random seeds, a Rashomon set of near-optimal configurations, SGD-trained BPR-MF), compute deletion-based counterfactual explanations with five explainers, and measure whether an explanation found for one model still holds for the others.

> **Note.** The exact deletion module (`rsbench/cf.py`: exact fold-in after deleting
> interactions, and the explainers built on it) belongs to a separate method that is
> still under review. It is not included in this release yet; the module here only
> contains its interface and raises an error when called, so the experiment scripts
> that need it cannot run until it is added after that work is published. The models,
> data preparation, aggregation, tests and table scripts are complete.

## Setup

Python 3.12 on CPU. All experiments in the paper ran on one Windows 11 desktop
with 4 to 8 threads.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On Windows with an MKL build of NumPy you may need `set KMP_DUPLICATE_LIB_OK=TRUE`.
Every script resumes from the result files it finds, so a run can be stopped and
restarted.

## Data

Download the raw files yourself (their licences do not allow redistribution) and
place them under `data/raw/`:

| Dataset | File(s) expected in `data/raw/` | Source |
|---|---|---|
| MovieLens-1M | `ml-1m/ratings.dat`, `ml-1m/movies.dat`, `ml-1m/users.dat` | https://grouplens.org/datasets/movielens/1m/ |
| Amazon Books | `Books_rating.csv` (columns `Id, Title, User_id, review/score, review/time`) | Kaggle, "Amazon Books Reviews": https://www.kaggle.com/datasets/mohamedbakhet/amazon-books-reviews |
| Douban movies | `moviereviews_cleaned.txt` (tab-separated, columns `user_id, movie_id, rating, time`) | Kaggle, "Douban dataset (rating+review+side information)", research use only: https://www.kaggle.com/datasets/fengzhujoey/douban-datasetratingreviewside-information |
| Yelp | `yelp_extracted/yelp_academic_dataset_review.json`, `yelp_extracted/yelp_academic_dataset_business.json` | https://business.yelp.com/data/resources/open-dataset/ |

Then build the processed benchmarks (k-core filtering, Amazon edition merging):

```
python prepare_data.py              # or e.g.  python prepare_data.py ml1m
```

This writes `data/processed/`. Set `RSBENCH_DATA` to use another folder.
Results go to `results/` (set `RSBENCH_RESULTS` to change it).

## Reproducing the paper

Hyper-parameters of ALS and iALS were tuned on the validation split:

```
python -m experiments.tune_als --datasets ml1m,amazon,douban,yelp --models ALS,iALS
```

Main runs (seeds condition):

```
python -m experiments.p1_multiplicity --dataset ml1m --model iALS --k 128 --lam 100 --alpha 1
python -m experiments.p1_multiplicity --dataset amazon --model iALS --k 128 --lam 100 --alpha 5
python -m experiments.p1_multiplicity --dataset douban --model iALS --k 128 --lam 100 --alpha 1
python -m experiments.p1_multiplicity --dataset ml1m --model ALS --k 128 --lam 30
```

Rashomon and SGD conditions (repeat for each dataset named in the paper):

```
python -m experiments.p1_multiplicity --dataset ml1m --model iALS --mode rashomon --eps 0.05 --users 400
python -m experiments.p1_multiplicity --dataset ml1m --model iALS --mode sgd --seeds 10 --users 400
```

Aggregation, tests and tables:

```
python analysis/agg_p1.py
python analysis/tables_p1.py
python analysis/size_p1.py
```

### Retraining check, Rashomon search, size and margin controls

These scripts use the result files of the runs above. Trained models are cached in
`results/model_cache/` (set `MMCE_CACHE` to change it). All except `rashomon_search`
call the withheld module and need it to run.

| Script | What it does |
|---|---|
| `experiments/rashomon_search.py` | random hyper-parameter search in two stages (stage 2 samples around the best configuration of stage 1) |
| `experiments/rashomon_transfer.py` | the main protocol on the configurations within `--eps` of the best one, including the multi-model explainer on held-out models |
| `experiments/retraining_check.py` | deletes each explanation from the training data, retrains the model and compares with the fold-in |
| `experiments/size_margin_controls.py` | exact greedy padded to the size of the first-order explanation, padded with random items, or continued to a margin; `--mode budget50` varies budget and list length |
| `experiments/multiplicity_common.py` | shared code: faster ALS solvers, model cache, user sample, margins and model disagreement, process pool |

```
python -m experiments.rashomon_search --dataset ml1m --model iALS --n 40
python -m experiments.rashomon_search --dataset ml1m --model iALS --n 30 --stage 2
python -m experiments.rashomon_transfer --dataset ml1m --model iALS --eps 0.05
python -m experiments.rashomon_transfer --dataset ml1m --model iALS --eps 0.05 --pick spread
python -m experiments.retraining_check --cond ml1m_iALS
python -m experiments.size_margin_controls --cond ml1m_iALS_seeds
python -m experiments.size_margin_controls --cond ml1m_iALS_seeds --mode budget50
```

Repeat the search (Yelp: `--n 24`, then `--n 20 --stage 2`) and the transfer runs
(`--eps` 0.01, 0.02, 0.05, 0.1) for ml1m iALS and ALS, and amazon, douban and yelp iALS.
The retraining check takes `ml1m_iALS`, `ml1m_ALS` and `amazon_iALS`; the controls take
`<dataset>_<model>_seeds` or `<dataset>_<model>_rashomon` (the sets of `p1_multiplicity`).

Statistics (user bootstrap intervals, Wilcoxon tests with Holm correction, GEE, and the
check of the sufficient condition for transfer):

```
python -m analysis.transfer_statistics
python -m analysis.agreement_and_sets
python analysis/print_tables.py
```

| Table in the paper | Experiment | Values in `analysis/out/` |
|---|---|---|
| 1 Datasets | `prepare_data.py` | LaTeX table from `analysis/tables_p1.py` |
| 2 Retraining | `retraining_check` | `multiplicity_retrain.csv` |
| 3 Transfer | `p1_multiplicity`, `rashomon_transfer` | `multiplicity_transfer_ci.csv`, `multiplicity_jaccard.csv`, `multiplicity_sets.csv` |
| 4 Rashomon against seeds (GEE) | same runs | `multiplicity_gee.csv`, `multiplicity_gee_by_cell.csv` |
| 5 Size, 6 Margin | `size_margin_controls` | `multiplicity_sizectl.csv` |
| 7 Sufficient condition | `size_margin_controls`, `rashomon_transfer` | `multiplicity_margin_auc.csv` |
| 8 Sensitivity | `rashomon_transfer`, `size_margin_controls --mode budget50` | `multiplicity_transfer_ci.csv`, `multiplicity_budget50.csv` |
| 9 Multi-model explainer | `p1_multiplicity`, `rashomon_transfer` | `multiplicity_robust_all.csv` |
| A.10 SGD, B.11 Grid sets | `p1_multiplicity` (`--mode sgd`, `--mode rashomon`) | `multiplicity_transfer_ci.csv`, `multiplicity_jaccard.csv`, `multiplicity_robust_all.csv` |
| C.12 Configurations | `rashomon_search`, `tune_als` | `multiplicity_search_best.csv` |

## Outputs

`analysis/out/` holds the aggregated CSV files. `tables_p1.py` and
`size_p1.py` also write LaTeX tables and figures to `paper/` (set `PAPER_DIR` to change
it); the values of the other tables are in the CSV files listed above.

## Citation

[Citation to be added after publication.]

## Licence

MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
