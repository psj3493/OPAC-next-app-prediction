# SOI: expected tables

The SOI data cannot be shared, because the consent of the participants did not cover it. The scripts run on any study
with the same kind of tables (CSV files):

| File | Columns |
|:--|:--|
| `openings.csv` | `user` any identifier; `time` local time in seconds since 1970; `day` study day, from 1; `app` name of the app in the foreground |
| `categories.csv` | `app`, `category` |
| `screen.csv` (daily use only) | `user`, `day`, `second` since midnight, `on` 1 or 0 |

Days 1 to 14 are before the intervention, days 15 to 35 during it. Different names of the same app have to be unified,
and system screens such as the launcher removed, before the table is written. The target apps of the alert evaluation are
those of the categories `SNS/community`, `video` and `game`.

```
python soi/prepare.py       --openings openings.csv
                            # then train and run everything in EXPERIMENTS.md with --data SOI
python soi/daily_use.py     --screen screen.csv
python soi/weeks.py
python soi/alerts.py        --data SOI --categories categories.csv
python analysis/chains.py   --data SOI --categories categories.csv
python analysis/weights.py  --data SOI --periods
```

The scripts do not store the original identifiers and write means and quantiles over users to `work/SOI/tables/`. The
files in `work/SOI/` and `work/SOI/results/` hold values of single app openings and must stay where the data are.
