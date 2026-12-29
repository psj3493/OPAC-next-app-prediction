import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opac.data import build_dataset, build_log, sessions_by_gap   # noqa: E402

N_APPS, N_USERS = 40, 6


def synthetic_records(seed=0, sessions=60) -> pd.DataFrame:
    """Openings of a few invented users, each with own favourite apps and own switches."""
    rng = np.random.default_rng(seed)
    rows = []
    for user in range(N_USERS):
        next_app = rng.dirichlet(np.full(N_APPS, .08), size=N_APPS)
        time = 1_600_000_000
        for _ in range(sessions):
            time += int(rng.integers(3600, 20000))
            app = int(rng.integers(N_APPS))
            for _ in range(int(rng.integers(3, 15))):
                rows.append((user, time, app))
                time += int(rng.integers(1, 200))
                app = int(rng.choice(N_APPS, p=next_app[app]))
    records = pd.DataFrame(rows, columns=["user", "time", "app"])
    records["session"] = sessions_by_gap(records)
    return records


@pytest.fixture(scope="session")
def log():
    return build_log("synthetic", synthetic_records(), N_APPS, N_USERS)


@pytest.fixture(scope="session")
def data(log):
    return build_dataset(log)


class RandomBackbone:
    """Backbone output with random but fixed numbers."""

    def __init__(self, data, dim=8, seed=0):
        rng = np.random.default_rng(seed)
        self.data = data
        h = rng.normal(size=(len(data.user), dim)).astype(np.float32)
        self.hidden = h / np.linalg.norm(h, axis=1, keepdims=True)
        z = rng.normal(size=(len(data.user), data.n_apps)).astype(np.float32)
        z[np.arange(len(z)), data.current] = -1000
        self.table = z - np.log(np.exp(z).sum(1, keepdims=True))
        self.hit_prob = np.exp(self.table[np.arange(len(z)), data.next_app].astype(float))

    def log_probs(self, rows):
        return self.table[rows]


@pytest.fixture(scope="session")
def backbone(data):
    return RandomBackbone(data)
