# Commands behind the tables and figures

`DATA` is LSApp, Tsinghua or SOI, `MODEL` one of the six backbones, `SEED` 1, 2 or 3. Run a line for every combination.
A GPU is only needed to save time in training, for the learned corrections, retraining, fine-tuning, MAPLE and
STAP.

## Runs

```
python experiments/prepare.py         --data DATA --source FILE                 # SOI: soi/prepare.py, see SOI.md
python experiments/train.py           --data DATA --model MODEL --seed SEED
python experiments/run_opac.py        --data DATA --model MODEL --seed SEED
python experiments/run_opac.py        --data DATA --model MODEL --seed SEED --ablation --combiners
python experiments/run_opac.py        --data DATA --model none                  # without a neural backbone
python experiments/run_corrections.py --data DATA --model MODEL --seed SEED
python experiments/run_predictors.py  --data DATA
python experiments/run_stap.py        --data DATA [--tune]
python experiments/run_record_swap.py --data DATA --model MODEL --seed SEED
python experiments/run_updating.py    --data DATA --model MODEL --seed SEED
python experiments/run_sensitivity.py --data DATA --model MODEL --seed SEED
python experiments/run_robustness.py  --data DATA --model MODEL --seed SEED --part records | transfer | long | unseen | situations
python experiments/run_timing.py      --data DATA --model MODEL --seed SEED
python experiments/summarize.py       --data DATA                               # tables in work/DATA/tables/
python analysis/errors.py             --data DATA [--corrections | --variants | --records]
```

MAPLE (needs `transformers`, a GPU, and `t5-small`):

```
python predictors/maple/make_texts.py --data DATA [--source ZIP]
python predictors/maple/train.py --texts work/DATA/maple --stage 1 --start t5-small --out work/DATA/maple/stage1
python predictors/maple/train.py --texts work/DATA/maple --stage 2 --start work/DATA/maple/stage1 --out work/DATA/maple/stage2
python predictors/maple/score.py --data DATA --trained work/DATA/maple/stage2
```

## Tables and figures

| Item | Script |
|:--|:--|
| Fig. 2, Fig. 3 b and c (app-chain distance) | `analysis/chains.py` |
| Fig. 3 a (daily use) | `soi/daily_use.py` |
| Table 2, Table C.1 (backbones without and with OPAC) | `run_opac.py` |
| Fig. 4, Tables C.3 and C.4 (systematic prediction error) | `analysis/errors.py`, with `--corrections` for C.4 |
| Table 3, Appendix C.3 (records of other users) | `run_record_swap.py`, `analysis/errors.py --records` |
| Table 4 (other corrections, app predictors, simple rules) | `run_corrections.py`, `run_predictors.py`, MAPLE |
| STAP (additional app predictor) | `run_stap.py` |
| Tables 5 and D.1 (ablation) | `run_opac.py --ablation`, `run_opac.py --model none` |
| Table C.5 (linear mixture), other combiners of the same evidence | `run_opac.py --combiners` |
| Table C.6 (error left and own error of the variants) | `analysis/errors.py --variants` |
| Fig. 5 (settings, longer inputs), Table B.3 (smaller sets of cues) | `run_sensitivity.py`, `run_robustness.py --part long` |
| Fig. 6, Tables E.1 and E.2, Fig. E.1 (weights) | `analysis/weights.py`, `run_robustness.py --part transfer` |
| Table 6 (updating the model itself, time) | `run_updating.py`, `run_timing.py` |
| Fig. 7, Appendix C.4 (by week and by app-chain change) | `soi/weeks.py` |
| Table 7 (alert timing) | `soi/alerts.py` |
| Table B.1 (settings) | `configs/`; searches: `train.py --grid`, `run_corrections.py --tune`, `run_updating.py --tune` |
| Table C.2, Fig. C.1 (unseen users) | `run_robustness.py --part unseen` |
| Table D.2 (false, missing and swapped records) | `run_robustness.py --part records` |

`python figures/make_figures.py` draws the data figures from the tables. Their layout is simpler than in the paper.
Not included: the drawing of the method (Fig. 1), the sketch in Fig. 2 a, the descriptive tables of the data sets
(Tables 1, A.1 and A.2), the figures of the study procedure, and the grid searches of
the app predictors except STAP. Their chosen settings are in `configs/`.
