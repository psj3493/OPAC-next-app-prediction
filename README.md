# OPAC: Online Personalized App-wise Correction

Code for the paper *OPAC: Online personalized app-wise correction of systematic prediction error in next-app
prediction*.

OPAC is attached to a frozen next-app prediction model. It keeps two kinds of personal records, corrects the
probability of every candidate app with 29 weights that are fitted once, and is updated after every app opening by
counting and storing only. The backbone is never trained again.

| Part of the paper | Code |
|:--|:--|
| Online Personal Habit Profile, Contextual Memory Bank | `opac/records.py` |
| Base probability, candidates, evidence (Eqs. 2 to 11) | `opac/evidence.py` |
| App-wise Probability Correction (Eqs. 12 to 17) | `opac/correction.py` |
| Algorithm 1, one app opening at a time | `opac/online.py` |
| Records of other users (Section 4.3.3, Appendix C.3) | `opac/swap.py` |

This repository holds code only. It contains no usage data, trained models, results, or figures.

## Setup

Python 3.10 or later, and `g++` with OpenMP for the three app predictors written in C++.

```
pip install -r requirements.txt
python -m pytest tests          # uses invented data only
```

## Data

- **LSApp:** `lsapp.tsv.gz` from https://github.com/aliannejadi/LSApp
- **Tsinghua App Usage Dataset:** from https://fi.ee.tsinghua.edu.cn/appusage/ ; put `App_usage_trace.txt`,
  `App2Category.txt`, `Categorys.txt` and `base_poi.txt` into one zip file
- **SOI** (Smartphone Overuse Intervention) cannot be shared. The scripts for it are included, and
  [docs/SOI.md](docs/SOI.md) describes the tables they expect.

## Quick start

```
python experiments/prepare.py  --data LSApp --source lsapp.tsv.gz
python experiments/train.py    --data LSApp --model GRU --seed 1
python experiments/run_opac.py --data LSApp --model GRU --seed 1
```

The last command prints Hit@1, Hit@5 and log loss of the backbone and of OPAC. The other backbones are `LSTM`,
`Transformer`, `AppUsage2Vec`, `AttenTransformer` and `Mamba`. All files are written to `work/`.
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) lists the command behind every table and figure.

To attach OPAC to a model of your own, write its hidden states and output layer as described in
`opac.pipeline.BackboneOutput`, or call `opac.online.OnlineOPAC` with its log probabilities and hidden state.

## Folders

| Folder | Content |
|:--|:--|
| `opac/` | the method, data split, backbones, training, metrics and tests |
| `configs/` | final settings of every method for each data set |
| `corrections/` | temperature scaling, kNN-LM, Adaptive and Robust kNN-MT, RELAY, ReAd |
| `predictors/` | APPM, HiNextApp, SeqMF, MAPLE, STAP, and simple rules |
| `updating/` | retraining and fine-tuning per user |
| `experiments/` | one script per experiment, and `summarize.py` for the tables |
| `analysis/` | systematic prediction error, learned weights, app-chain distance |
| `soi/` | preparation of SOI, results by week, evaluation of alert timing |
| `figures/` | data figures from the tables |
| `tests/` | tests on invented data |

## Protocol

- Consecutive openings of the same app are merged. The sessions of each user are split in time order into 50% training
  (P), 10% early stopping (A), 10% choice of settings (B), 10% fitting of the correction (C) and 20% test (D). In SOI
  the intervention period is a second test part (E).
- OPAC uses all switches recorded up to the prediction, 20 similar moments, 20 candidates and an L2 strength of 5e-5 on
  every data set. In a sensitivity analysis, limiting the length of the switch records (`--window`) made little
  difference. The test records of the public data sets were used in several analyses, including this one.
- Metrics are averaged per user, then over three seeds. Tests are paired bootstraps over users, Holm-corrected.

This is a cleaned version of the research code. Results can differ slightly from the published ones, because training
depends on the hardware and on library versions.

## License

MIT, see [LICENSE](LICENSE). Parts of `corrections/` and one backbone were adapted from other projects under the MIT
license, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
