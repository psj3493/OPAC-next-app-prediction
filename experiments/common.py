"""Shared parts of the experiment scripts: arguments, folders and result files.

work/<DATA>/data.npz, log.npz                    written by prepare.py
work/<DATA>/backbones/<MODEL>_<SEED>/            written by train.py
work/<DATA>/results/<EXPERIMENT>/<RUN>.npz       result arrays "<method>|<stage>", see opac/metrics.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opac.data import LOG_COLUMNS, Dataset, Log, load_config     # noqa: E402
from opac.metrics import summary                                 # noqa: E402


def arguments(description, model=True, **extra):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="LSApp, Tsinghua or SOI")
    p.add_argument("--work", default="work")
    if model:
        p.add_argument("--model", required=True, help="backbone, e.g. GRU")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--device", default="auto")
    for name, options in extra.items():
        p.add_argument("--" + name.replace("_", "-"), **options)
    a = p.parse_args()
    a.config = load_config(a.data)
    a.folder = Path(a.work) / a.data
    if model:
        from opac.training import device_name
        a.device = device_name(a.device)
        a.run = f"{a.model}_{a.seed}"
    return a


def load_data(a) -> Dataset:
    return Dataset.load(a.folder / "data.npz")


def save_log(log: Log, path) -> None:
    np.savez_compressed(path, name=log.name, n_apps=log.n_apps, n_users=log.n_users,
                        **{k: getattr(log, k) for k in LOG_COLUMNS})


def load_log(a) -> Log:
    with np.load(a.folder / "log.npz") as z:
        return Log(str(z["name"]), int(z["n_apps"]), int(z["n_users"]), *(z[k] for k in LOG_COLUMNS))


def backbone_folder(a, model=None, seed=None, tag="") -> Path:
    return a.folder / "backbones" / f"{model or a.model}_{seed or a.seed}{tag}"


def load_backbone(a, data):
    from opac.pipeline import BackboneOutput
    return BackboneOutput(data, backbone_folder(a))


def settings(a, **changes):
    from opac.pipeline import Settings
    return Settings(**{**a.config["opac"], **changes})


def test_stages(data) -> str:
    return "DE" if "E" in data.stages else "D"


def save_results(a, experiment: str, run: str, results: dict[str, np.ndarray], user, info=None, show=True) -> None:
    """results: "<method>|<stage>" -> result array; user: stage -> user of every row."""
    folder = a.folder / "results" / experiment
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{run}.npz", **{k: np.asarray(v, np.float32) for k, v in results.items()},
                        **{f"user|{s}": u for s, u in user.items()})
    if info is not None:
        (folder / f"{run}.json").write_text(json.dumps(info, indent=1, default=float))
    if show:
        for k, v in results.items():
            m = summary(v, user[k.rsplit("|", 1)[1]])
            print(f"{a.data} {run} {k:42s} Hit@1 {m['Hit@1']:6.2f}  Hit@5 {m['Hit@5']:6.2f}  log loss {m['LogLoss']:.4f}",
                  flush=True)


def load_results(folder, run) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    with np.load(Path(folder) / f"{run}.npz") as z:
        users = {k[5:]: z[k] for k in z.files if k.startswith("user|")}
        return {k: z[k] for k in z.files if not k.startswith("user|")}, users


def by_stage(results: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {f"{name}|{s}": v for name, r in results.items() for s, v in r.items()}
