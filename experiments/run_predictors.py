"""App predictors without a backbone and simple rules (Table 4).

    python experiments/run_predictors.py --data LSApp [--methods APPM HiNextApp SeqMF MRU MFU 3-gram]

STAP and MAPLE have their own scripts, see run_stap.py and predictors/maple/."""
import tempfile
from pathlib import Path

from common import arguments, load_data, save_results, test_stages
from predictors import programs, rules

METHODS = ("APPM", "HiNextApp", "SeqMF", "MRU", "MFU", "3-gram")

if __name__ == "__main__":
    a = arguments(__doc__, model=False, methods=dict(nargs="+", default=METHODS), seeds=dict(nargs="+", type=int))
    data = load_data(a)
    stages = test_stages(data)
    user = {s: data.user[data.rows(s)] for s in stages}
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / "samples.bin"
        programs.write_input(data, table)
        for m in a.methods:
            for seed in (a.seeds or a.config["seeds"]) if m == "SeqMF" else (1,):
                results, info = {}, {}
                if m in programs.FIELDS:
                    r = programs.run(m, table, Path(tmp) / "out.bin", a.config["predictors"][m], seed=seed)
                    results = {f"{m}|{s}": r[data.rows(s)] for s in stages}
                elif m == "MRU":
                    results = {f"{m}|{s}": rules.mru(data, data.rows(s)) for s in stages}
                else:
                    order = 1 if m == "MFU" else 3
                    info["weights"] = w = rules.tune_ngram(data, order=order)
                    results = {f"{m}|{s}": rules.ngram(data, data.rows(s), w, order) for s in stages}
                save_results(a, "predictors", f"{m}_{seed}", results, user, info)
