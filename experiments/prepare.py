"""Step 1: raw logs -> samples and split.

    python experiments/prepare.py --data LSApp    --source lsapp.tsv.gz
    python experiments/prepare.py --data Tsinghua --source Tsinghua_App_Usage_Dataset.zip

SOI cannot be shared; soi/prepare.py builds the same files from a table of app openings (docs/SOI.md)."""
import numpy as np

from common import arguments, save_log
from opac.data import STAGES, build_dataset, build_log, read_lsapp, read_tsinghua

if __name__ == "__main__":
    a = arguments(__doc__, model=False, source=dict(required=True))
    records, n_apps, n_users = {"LSApp": read_lsapp, "Tsinghua": read_tsinghua}[a.data](a.source)
    log = build_log(a.data, records, n_apps, n_users)
    data = build_dataset(log)
    a.folder.mkdir(parents=True, exist_ok=True)
    data.save(a.folder / "data.npz")
    save_log(log, a.folder / "log.npz")
    print(a.data, {s: int((data.stage == i).sum()) for i, s in enumerate(STAGES)}, "samples,",
          len(np.unique(data.user)), "users", len(np.unique(data.user[data.rows("D")])), "scored")
