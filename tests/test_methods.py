"""The compared methods on invented data: valid probabilities, no use of later apps."""
import copy
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from corrections.common import Frozen                                 # noqa: E402
from corrections.methods import METHODS, evaluate, fit                # noqa: E402
from opac import backbones, training                                  # noqa: E402
from opac.data import load_config                                     # noqa: E402
from opac.metrics import summary                                      # noqa: E402
from opac.pipeline import BackboneOutput                              # noqa: E402
from predictors import programs, rules                                # noqa: E402
from predictors.stap import stap                                      # noqa: E402
from updating.finetune import finetune                                # noqa: E402
from updating.retrain import evaluate as evaluate_net, retrain        # noqa: E402

SETTINGS = {"kNN-LM": dict(k=16, temperature=.3, share=.3), "Adaptive kNN-MT": dict(k=8, temperature=.3, epochs=1),
            "Robust kNN-MT": dict(k=8, temperature=.3, epochs=1), "RELAY": dict(optimizer="adam", lr=1e-4, epochs=2),
            "ReAd": dict(k=5, loss_weight=.5, kept=4, lr=1e-3, epochs=1, fit_on="C")}


@pytest.fixture(scope="module")
def folder(data, tmp_path_factory):
    folder = tmp_path_factory.mktemp("GRU_1")
    net, info = training.train(data, "GRU", dict(length=20, size=16), 1, max_epochs=2, log=lambda *_: None)
    training.save(net, info, data, folder)
    return folder


@pytest.fixture(scope="module")
def frozen(data, folder):
    return Frozen(data, BackboneOutput(data, folder))


@pytest.mark.parametrize("method", METHODS)
def test_corrections_give_probabilities(method, data, frozen):
    predict, rows, seen = fit(method, frozen, SETTINGS.get(method, {})), data.rows("D"), 0
    for place, p in predict("D"):
        place, p = place.numpy(), p.numpy()
        assert np.allclose(p.sum(1), 1, atol=1e-4) and (p >= 0).all()
        assert p[np.arange(len(p)), data.current[rows[place]]].max() < 1e-6
        seen += len(p)
    assert seen == len(rows)
    assert np.isfinite(evaluate(frozen, predict, "D")).all()


def test_neighbours_are_earlier_moments_of_the_same_user(data, frozen):
    rows = data.rows("D")
    for place, near, _, valid in frozen.neighbours("D", 16):
        q, near, valid = rows[place.numpy()][:, None], near.numpy(), valid.numpy()
        assert ((near < q) | ~valid).all() and ((data.user[near] == data.user[q]) | ~valid).all()
        assert ((data.stage[near] > 0) | ~valid).all()
        assert ((data.next_app[near] != data.current[q]) | ~valid).all()


@pytest.mark.parametrize("model", backbones.MODELS if hasattr(backbones, "MODELS") else ["GRU"])
def test_backbones_give_finite_scores(model, data):
    settings = {**load_config("LSApp")["backbones"][model], "size": 1 if model in ("Transformer", "Mamba") else 16}
    net = backbones.make(model, data.n_apps, data.n_users, **settings).eval()
    x, sec, user, y = training.Tensors(data).batch(torch.arange(32))
    z, h = backbones.scores(net, x, sec, user)
    assert z.shape == (32, data.n_apps) and torch.isfinite(h).all()
    assert (z.softmax(1).gather(1, x[:, :1, 0] - 1) < 1e-6).all()                   # never the current app


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("name", ["APPM", "HiNextApp", "SeqMF"])
def test_predictors_ignore_later_apps(name, data, tmp_path):
    s = {**load_config("LSApp")["predictors"][name]}
    if name == "SeqMF":
        s |= dict(dim=8, iterations=5)
    changed = copy.deepcopy(data)
    last = np.array([r[-1] for r in data.user_slices().values()])
    changed.next_app[last] = (changed.next_app[last] + 1) % data.n_apps
    out = []
    for i, d in enumerate((data, changed)):
        programs.write_input(d, tmp_path / f"{i}.in")
        out.append(programs.run(name, tmp_path / f"{i}.in", tmp_path / f"{i}.out", s))
    rows = np.setdiff1d(data.rows("D"), last)
    assert np.allclose(out[0][rows], out[1][rows], atol=1e-6)
    assert np.isfinite(out[0][rows]).all() and (out[0][rows][:, 0] >= 1).all()


def test_simple_rules_learn_personal_habits(data):
    rows, user = data.rows("D"), data.user[data.rows("D")]
    hit = [summary(rules.ngram(data, rows, order=n), user)["Hit@1"] for n in (1, 3)]
    assert hit[1] > hit[0] > 100 / data.n_apps


def test_updating(data, folder):
    net, info = retrain(data, folder, "D", "scratch")
    assert info["samples"] == len(data.rows("PABC"))
    assert np.isfinite(evaluate_net(net, data, "D")).all()
    out, cost = finetune(data, folder, "last", 1e-3, 1, 10, "D")
    assert np.isfinite(out).all() and cost["updates"] > 0


def test_settings_of_all_methods_are_complete():
    for name in ("LSApp", "Tsinghua", "SOI"):
        c = load_config(name)
        for b in c["backbones"]:
            assert set(c["corrections"][b]) == set(METHODS) - {"Temperature"}
            assert all(b in c["finetuning"][k] for k in ("all", "last"))
        assert set(c["predictors"]) == {*programs.FIELDS, "STAP"}
        assert all(set(programs.FIELDS[p]) == set(c["predictors"][p]) for p in programs.FIELDS)


def test_stap(data, log):
    small = dict(size=16, layers=1, heads=2, inner=16)
    net, info = stap.train(data, log, 64, 4096, 1, max_epochs=3, net_settings=small, report=lambda *_: None)
    assert np.isfinite(info["loss_A"])
    rows, scores = data.rows("D"), stap.app_scores(net, data, log, "D", 64)
    assert np.isfinite(scores).any(1).all()
    changed = copy.deepcopy(log)                                        # another last opening of every user
    last = np.flatnonzero(np.r_[log.user[1:] != log.user[:-1], True])
    changed.app[last] = np.where(log.app[last] == 0, 1, 0)
    keep = ~np.isin(rows, [r[-1] for r in data.user_slices().values()])
    assert np.allclose(scores[keep], stap.app_scores(net, data, changed, "D", 64)[keep], atol=1e-4)
    mix = stap.calibrate(data, [stap.app_scores(net, data, log, "C", 64)])
    result = stap.evaluate(data, "D", scores, stap.overall_shares(data, "PABC"), **mix)
    assert np.isfinite(result).all() and (result[:, 0] >= 1).all()
