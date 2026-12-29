"""The SOI scripts on invented data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "soi")]

N_APPS = 24


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    folder = tmp_path_factory.mktemp("soi")
    rng = np.random.default_rng(0)
    rows = []
    for user in range(5):
        follow = rng.dirichlet(np.full(N_APPS, .15), size=N_APPS)
        for day in range(1, 36):
            for hour in (9, 12, 15, 18, 21):
                second = hour * 3600 + int(rng.integers(3000))
                app = int(rng.integers(N_APPS))
                for _ in range(20):
                    rows.append((f"user{user}", (19000 + user + day - 1) * 86400 + second, day, f"app{app:02d}"))
                    second += int(rng.integers(2, 100))
                    app = int(rng.choice(N_APPS, p=follow[app]))
    pd.DataFrame(rows, columns=["user", "time", "day", "app"]).to_csv(folder / "openings.csv", index=False)
    kinds = ["SNS/community", "video", "game", "shopping", "messenger", "tools"]
    pd.DataFrame(dict(app=[f"app{i:02d}" for i in range(N_APPS)], category=[kinds[i % 6] for i in range(N_APPS)])
                 ).to_csv(folder / "categories.csv", index=False)
    run(folder, "soi/prepare.py", "--openings", folder / "openings.csv")
    run(folder, "experiments/train.py", "--data", "SOI", "--model", "GRU", "--seed", 1, "--max-epochs", 1,
        "--device", "cpu")
    return folder


def run(folder, script, *args):
    subprocess.run([sys.executable, script, *map(str, args), "--work", str(folder / "work")], check=True, cwd=ROOT)


def test_periods(work):
    from opac.data import Dataset
    data, first = Dataset.load(work / "work/SOI/data.npz"), np.load(work / "work/SOI/first_day.npy")
    day = data.time // 86400 - first[data.user] + 1
    assert data.stages == "PABCDE"
    assert day[data.stage < 5].max() == 14 and day[data.stage == 5].min() == 15 and day.max() == 35


def test_alerts(work):
    run(work, "soi/alerts.py", "--data", "SOI", "--categories", work / "categories.csv", "--models", "GRU", "--seeds", 1)
    t = pd.read_csv(work / "work/SOI/tables/alerts.csv").set_index("method")
    assert len(t) == 11
    assert t.precision.between(0, 100).all() and (t.alerts_per_day <= 9.01).all()
    assert t.precision["OPAC"] > t.precision["random moments"]


def test_chains_and_weights_by_period(work):
    run(work, "analysis/chains.py", "--data", "SOI", "--categories", work / "categories.csv", "--switches", 100,
        "--processes", 2)
    total = pd.read_csv(work / "work/SOI/tables/chains.csv").set_index("week")["mean"]
    parts = pd.read_csv(work / "work/SOI/tables/chains_by_category.csv").groupby("week")["mean"].sum()
    assert np.allclose(total, parts)
    run(work, "analysis/weights.py", "--data", "SOI", "--periods", "--models", "GRU", "--seeds", 1)
    assert len(pd.read_csv(work / "work/SOI/tables/weights_by_period.csv")) == 4


def test_placing_alerts_keeps_the_gap():
    from alerts import find_threshold, place
    rng = np.random.default_rng(1)
    time, score = np.sort(rng.integers(0, 86400, 300)), rng.random(300)
    chosen = place(time, score, .5, 1800)
    assert np.diff(time[chosen]).min() >= 1800
    t = find_threshold(time, score, 9, 1800)
    assert abs(len(place(time, score, t, 1800)) - 9) <= 1


def test_app_names_are_stored_for_the_categories(work):
    assert json.loads((work / "work/SOI/apps.json").read_text())[0] == "app00"


def test_weeks(work):
    """Invented result files in which the loss of the backbone grows from week to week and that of OPAC does not."""
    from opac.data import Dataset, load_config
    from weeks import FILES
    folder, config = work / "work/SOI", load_config("SOI")
    data, first = Dataset.load(folder / "data.npz"), np.load(folder / "first_day.npy")
    rng = np.random.default_rng(0)
    for file, methods in FILES.items():
        (folder / "results" / file).mkdir(parents=True, exist_ok=True)
        for model in config["backbones"]:
            for seed in config["seeds"]:
                out = {}
                for s in "DE":
                    rows = data.rows(s)
                    week = (data.time[rows] // 86400 - first[data.user[rows]]) // 7
                    out[f"user|{s}"] = data.user[rows]
                    for m in methods:
                        loss = 2 + rng.normal(0, .01, len(rows)) + (0 if m == "OPAC" else .1 * week)
                        name = m if s == "E" else m.replace("twice", "once")
                        out[f"{name}|{s}"] = np.column_stack([np.ones(len(rows)), loss, loss, loss])
                ending = "_scratch" if file == "updating" else ""
                np.savez(folder / "results" / file / f"{model}_{seed}{ending}.npz", **out)
    subprocess.run([sys.executable, "soi/weeks.py", "--work", str(work / "work")], check=True, cwd=ROOT)
    t = pd.read_csv(folder / "tables/by_week.csv").groupby(["method", "period"]).log_loss.mean()
    assert abs(t["OPAC", "week 5"] - t["OPAC", "before"]) < .01
    assert .25 < t["Backbone", "week 5"] - t["Backbone", "before"] < .35
    change = pd.read_csv(folder / "tables/by_change.csv")
    assert set(change.change) == {"little", "much"}
    tests = pd.read_csv(folder / "tables/by_change_tests.csv").set_index("method")
    assert np.isfinite(tests[["slope", "slope_low", "slope_high"]]).all().all() and tests.slope_p.between(0, 1).all()


def test_trend_over_the_weeks():
    from weeks import trend
    rng = np.random.default_rng(0)
    x, z = rng.random((60, 3)), rng.random((60, 3))
    y = rng.random((60, 1)) + 2 * x + .5 * z + rng.normal(0, .05, (60, 3))
    draws, shuffles = rng.integers(0, 60, (200, 60)), [rng.random((60, 3)).argsort(1) for _ in range(200)]
    s, low, high, p = trend(x, y, z, draws, shuffles)
    assert abs(s - .2) < .01 and low < s < high and p < .01
    assert trend(x, rng.random((60, 3)), z, draws, shuffles)[3] > .05


def test_daily_use():
    from daily_use import minutes_per_day
    events = pd.DataFrame([(1, 1, 86400 - 600, 1), (1, 2, 1200, 0), (1, 2, 3000, 1), (1, 2, 3060, 1), (1, 2, 3600, 0)],
                          columns=["user", "day", "second", "on"])
    assert minutes_per_day(events).minutes.tolist() == [10, 30]
