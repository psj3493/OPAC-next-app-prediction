"""Texts for MAPLE (Khaokaew et al., 2024) on the split of this study.

    python predictors/maple/make_texts.py --data LSApp
    python predictors/maple/make_texts.py --data Tsinghua --source Tsinghua_App_Usage_Dataset.zip
    python predictors/maple/make_texts.py --data SOI --categories categories.csv

The public repository of MAPLE has no preprocessing code, so the texts were rebuilt from the paper and its examples.
Stage 1 asks for the category of the next app, given the categories used before; stage 2 asks for the app. Training
on P, validation on A. The apps listed for a user are those used in P in the training texts, and those used before the
scored part in the scored texts. The app categories of LSApp (lsapp_categories.json) were assigned by the authors of
this study after the categories of Google Play."""
from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from common import arguments, load_data, test_stages       # noqa: E402
from opac.data import STAGES                                # noqa: E402

LENGTH = 15
DAYS = ("Thursday", "Friday", "Saturday", "Sunday", "Monday", "Tuesday", "Wednesday")       # day 0 of the epoch


def lsapp_categories(source):
    from opac.data import read_lsapp
    table = json.loads((Path(__file__).parent / "lsapp_categories.json").read_text())
    names = sorted(table)                                  # apps are numbered in alphabetical order
    if source:
        assert read_lsapp(source)[1] == len(names)
    return np.array([table[n] for n in names], object)


def tsinghua_context(source, data):
    """Category of every app and the kinds of places near the base station of every sample."""
    with zipfile.ZipFile(source) as z:
        find = lambda name: z.open(next(n for n in z.namelist() if Path(n).name == name))
        names = {}
        for line in find("Categorys.txt").read().decode("utf-8", "ignore").splitlines():
            part = line.strip().split("\t")
            if len(part) == 2 and part[0].strip().isdigit():
                names[int(part[0])] = part[1].strip().strip("'").replace("\\", "").strip()
        category = np.full(data.n_apps, "Other", object)
        for app, c in pd.read_csv(find("App2Category.txt"), sep="\t", header=None).itertuples(index=False):
            category[app - 1] = names.get(c, "Other")
        places = pd.read_csv(find("base_poi.txt"), sep="\t")
        trace = pd.read_csv(find("App_usage_trace.txt"), sep=" ", header=None, usecols=[0, 1, 2],
                            names=["user", "stamp", "station"]).drop_duplicates(["user", "stamp"])
    kinds = {int(r[0]): [c for c, v in zip(places.columns[1:], r[1:]) if v > 0]
             for r in places.itertuples(index=False)}
    trace["time"] = pd.to_datetime(trace.stamp, format="%Y%m%d%H%M%S").astype("int64") // 10**9
    station = pd.DataFrame(dict(user=data.user, time=data.time)).merge(trace, how="left", on=["user", "time"]).station
    assert station.notna().all()
    return category, [kinds.get(int(s), []) for s in station]


class Texts:
    def __init__(self, data, category, places=None):
        self.data, self.category, self.places = data, category, places
        self.history = [(h[h > 0] - 1)[::-1] for h in data.inputs[:, :LENGTH, 0].astype(int)]    # oldest first
        self.after = defaultdict(Counter)
        for i in data.rows("P"):
            seen, nxt = self.categories(i), category[data.next_app[i]]
            for n in range(len(seen) + 1):
                self.after[seen[len(seen) - n:]][nxt] += 1

    def categories(self, i) -> tuple:
        return tuple(self.category[self.history[i]])

    def when(self, i) -> str:
        hour = int(self.data.time[i] // 3600 % 24)
        return f"On {DAYS[int(self.data.time[i] // 86400 % 7)]} {hour % 12 or 12:02d} {'AM' if hour < 12 else 'PM'}."

    def near(self, i) -> str:
        p = self.places[i] if self.places else []
        if not p:
            return ""
        return " This user is close to " + (" ,".join(p[:-1]) + " and " + p[-1] if len(p) > 1 else p[0]) + "."

    def used_categories(self, i) -> str:
        return "The apps " + ", ".join(f"'{c}'" for c in self.categories(i)) + "  are used prior to the prediction. "

    def stage1(self, i) -> tuple[str, str]:
        """The answer gives the three most frequent next categories in P after the longest known sequence."""
        seen = self.categories(i)
        count = next(self.after[seen[k:]] for k in range(len(seen) + 1) if seen[k:] in self.after)
        total = sum(count.values())
        top = ", ".join(("a " if n == 0 else "") + f"{c} app ({100 * v / total:.1f}%)"
                        for n, (c, v) in enumerate(count.most_common(3)))
        return (self.used_categories(i) + self.when(i) + self.near(i),
                f"Based on the global information, the next app will be {top}. ")

    def stage2(self, i, installed) -> tuple[str, str]:
        apps = "The apps " + ", ".join(str(x + 1) for x in self.history[i]) + "  are used prior to the prediction. "
        return (self.used_categories(i) + apps + self.when(i) + installed.get(int(self.data.user[i]), " .") + self.near(i),
                f"this user will use App {self.data.next_app[i] + 1}")

    def apps_of_users(self, stages) -> dict[int, list[int]]:
        rows = self.data.rows(stages)
        used = pd.DataFrame(dict(user=np.tile(self.data.user[rows], 2),
                                 app=np.r_[self.data.current[rows], self.data.next_app[rows]])).drop_duplicates()
        return {int(u): sorted(map(int, g)) for u, g in used.groupby("user").app}

    def describe(self, apps_of_users) -> dict[int, str]:
        out = {}
        for user, apps in apps_of_users.items():
            group = {}
            for x in apps:
                group.setdefault(self.category[x], []).append(str(x + 1))
            out[user] = " " + " - ".join(f"{c} : " + ", ".join(v) for c, v in group.items()) + "."
        return out


if __name__ == "__main__":
    a = arguments(__doc__, model=False, source={}, categories=dict(help="SOI: table with the columns app, category"))
    data, places = load_data(a), None
    if a.data == "Tsinghua":
        category, places = tsinghua_context(a.source, data)
    elif a.data == "LSApp":
        category = lsapp_categories(a.source)
    else:
        table = pd.read_csv(a.categories).set_index("app").category
        category = np.array([table.get(x, "other") for x in json.loads((a.folder / "apps.json").read_text())], object)
    texts, folder = Texts(data, category, places), a.folder / "maple"
    folder.mkdir(exist_ok=True)
    installed = texts.describe(texts.apps_of_users("P"))
    for part, stage in (("train", "P"), ("valid", "A")):
        for n, make in ((1, texts.stage1), (2, lambda i: texts.stage2(i, installed))):
            pd.DataFrame([make(i) for i in data.rows(stage)], columns=["text", "answer"]).to_csv(
                folder / f"stage{n}_{part}.csv", index=False)
    for stage in test_stages(data):
        candidates = texts.apps_of_users(STAGES[:STAGES.index(stage)])
        described = texts.describe(candidates)
        (folder / f"test_{stage}.json").write_text(json.dumps(dict(
            texts=[texts.stage2(i, described)[0] for i in data.rows(stage)],
            candidates={str(u): v for u, v in candidates.items()})))
    print("written", folder)
