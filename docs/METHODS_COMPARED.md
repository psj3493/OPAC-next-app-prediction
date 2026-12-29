# How the compared methods were moved to this task

All corrections read the probabilities and hidden states of the same frozen backbones. The memory of a user holds the
user's own earlier moments after stage P, the current app can never be the next app, and every user has the same weight in
fitting. Settings were chosen on B, the final fit used C (ReAd: C or P, whichever was better on B).

| Method | Code of the authors | Changes |
|:--|:--|:--|
| kNN-LM | urvashik/knnlm | personal memory; exact search |
| Adaptive kNN-MT | zhengxxn/adaptive-knn-mt | as above; one "epoch" is 100 updates |
| Robust kNN-MT | DeepLearnXMU/Robust-knn-mt | as above |
| RELAY | LIZESHENG13/RELAY | the dense score is the log probability of the backbone; only the correction is trained |
| ReAd | xingt-tang/ReAd | the memory holds the moments of all users before the scored stage |
| AppUsage2Vec | zzaebok/AppUsage2Vec | written anew from the paper with the settings of that code, which has no license |
| Atten-Transformer | LongLee220/TGT | the encoder is used as a backbone; early stopping as for the other backbones |
| MAPLE | recipe of the authors' training script | texts rebuilt from the paper, see `predictors/maple/make_texts.py`; T5-small |
| APPM, HiNextApp, SeqMF | none used | written from the papers |
| STAP | on request only | written from the paper, see below |

## STAP

Same network (5,566,408 parameters), virtual app numbers, optimizer and overlapping contexts as in the paper. Different
here:

- It is trained on the first records (P) of the same users and stopped on A. The transfer to other data sets, the main aim
  of the paper, is not tested.
- Only app openings are used, as for all methods, not the other event types of LSApp.
- Training stops after 200 epochs and 3,000 updates without a better loss on A (paper: 50 epochs).
- Apps not yet seen in the context get a probability from the overall app shares. Its weight and a temperature are fitted
  on C.
- Context length and batch size are chosen on B. For Tsinghua they are not in `configs/` yet, and `--tune` chooses them.

The comparison with STAP was added after the main results.

Temperature scaling follows Guo et al. (2017). `configs/*.json` holds all chosen settings. In `configs`, `top_k` of APPM is
the number of apps among which the opened app must be for a context to count as accurate.
