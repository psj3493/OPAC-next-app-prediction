import numpy as np
import pytest

from opac.combiners import LinearMixture
from opac.correction import cues, offsets, other_cues, score_candidates, softmax
from opac.data import user_weights
from opac.evidence import replay
from opac.metrics import score, summary
from opac.online import Moment, OnlineOPAC
from opac.pipeline import OPAC, SOURCES, PopularityOutput, Settings, ablations, average
from opac.stats import bootstrap_weights, compare, holm
from opac.swap import KINDS, OLDER, Donors, Records, swapped


@pytest.fixture(scope="module")
def model(data, backbone):
    return OPAC(data, backbone).fit("C")


def dense(model, stage):
    """Full distributions from candidate probabilities, built independently of score_candidates."""
    from opac.evidence import base_distribution
    e = model.evidence(stage)
    p = model.correction.predict(e)
    base = base_distribution(model.log_backbone(stage), *model.statistics(stage), model.base_params).astype(float)
    for i in range(len(base)):
        c = e.ids[i][e.ok[i]]
        base[i, c] = 0
        base[i] *= p[i, -1] / base[i].sum()
        base[i, c] = p[i, :-1][e.ok[i]]
    return base


def test_there_are_28_cues_and_one_intercept(model):
    assert len(model.correction.names) == 28
    assert len(model.correction.weights) == 29


def test_scores_equal_those_of_the_full_distribution(model, data):
    a, b = model.score("D"), score(dense(model, "D"), data.next_app[data.rows("D")])
    keep = np.minimum(a[:, 0], 10) == np.minimum(b[:, 0], 10)
    assert keep.mean() > .999
    assert np.allclose(a[:, 1:], b[:, 1:], atol=1e-4)


def test_zero_weights_give_the_base_probability(model):
    e = model.evidence("D")
    p = softmax(offsets(e))[0]
    assert np.allclose(np.where(e.ok, p[:, :-1], 0), np.where(e.ok, e.base, 0), atol=1e-6)


def test_online_equals_batch(model, data, backbone):
    batch = dense(model, "D")
    rows = data.rows("D")
    prev, cur = data.previous, data.current
    place = {int(r): i for i, r in enumerate(rows)}
    for user_rows in list(data.user_slices().values())[:3]:
        state = OnlineOPAC(model, backbone.hidden.shape[1], data.n_apps)
        for i in user_rows:
            if data.stage[i] == 0:
                state.record(int(prev[i]), int(cur[i]), int(data.next_app[i]))
                continue
            if data.stage[i - 1] == 0:
                state.end_training()
            p = state.predict(Moment(backbone.table[i], backbone.hidden[i], int(prev[i]), int(cur[i]),
                                     int(data.inputs[i, 0, 2]), int(data.inputs[i, 0, 1]), int(data.session_len[i])))
            assert abs(p.sum() - 1) < 1e-6 and p[cur[i]] < 1e-6
            if int(i) in place:
                assert np.abs(p - batch[place[int(i)]]).max() < 2e-3        # the batch code stores half precision
            state.update(int(data.next_app[i]))


def test_a_prediction_does_not_depend_on_later_apps(data, backbone, model):
    """Change every next app of the last ten queries of each user: earlier predictions stay the same."""
    import copy
    changed = copy.deepcopy(data)
    late = np.concatenate([r[-10:] for r in data.user_slices().values()])
    for i in late:
        changed.next_app[i] = (changed.next_app[i] + 1) % data.n_apps
    other = OPAC(changed, backbone)
    other.base_params, other.correction = model.base_params, model.correction
    rows = data.rows("D")
    first = np.concatenate([r[-10:-9] for r in data.user_slices().values()])     # the first changed one as well
    keep = ~np.isin(rows, np.setdiff1d(late, first))
    p, q = dense(model, "D"), dense(other, "D")
    assert np.allclose(p[keep], q[keep], atol=1e-9)
    assert not np.allclose(p[~keep], q[~keep], atol=1e-9)


def test_window_larger_than_the_log_equals_all_switches(data, backbone):
    a = OPAC(data, backbone).fit("C").score("D")
    b = OPAC(data, backbone, Settings(window=10**6)).fit("C").score("D")
    assert np.allclose(a, b)
    c = OPAC(data, backbone, Settings(window=30)).fit("C").score("D")
    assert not np.allclose(a, c)


def test_ablations_have_all_rows(data, backbone):
    out = ablations(data, backbone)
    assert len(out) == 11
    assert all(np.isfinite(v["D"]).all() and len(v["D"]) == len(data.rows("D")) for v in out.values())
    r = OPAC(data, PopularityOutput(data)).fit("C").score("D")
    assert np.isfinite(r).all()


def test_dropped_cues(model):
    x, names = cues(model.evidence("C"), ("memory",))
    assert x.shape[-1] == len(names) == 14


def test_save_and_load(model, data, backbone, tmp_path):
    model.save(tmp_path / "opac.json")
    again = OPAC(data, backbone).load(tmp_path / "opac.json")
    assert np.allclose(again.score("D"), model.score("D"))


def test_metrics_and_statistics():
    p = np.array([[.5, .3, .2], [.1, .2, .7]])
    r = score(p, np.array([1, 2]))
    assert r[:, 0].tolist() == [2, 1]
    s = summary(r, np.array([0, 1]))
    assert s["Hit@1"] == 50 and s["MRR@5"] == 75
    assert np.allclose(user_weights(np.array([3, 3, 8])), [.25, .25, .5])
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    w = bootstrap_weights(50, 1000)
    x = np.random.default_rng(0).normal(size=50)
    assert compare(x + 1, x, w)["p"] <= .002


def test_swapped_records(model, data, backbone):
    donors = Donors(data)
    own = OPAC(data, backbone, records=Records(donors.training, donors.later)).fit("C")
    assert np.allclose(own.score("D"), model.score("D"), atol=1e-5)        # the general code with the user's own records
    for kind in KINDS:
        r = donors.records(kind)
        assert np.isfinite(swapped(model, kind, donors).score("D")).all()
        for u in donors.users:
            assert len(r.later[u]) <= donors.n_later[u] and len(r.training[u]) <= donors.n_training[u]
            if kind != OLDER:
                assert (data.user[r.training[u]] != u).all() and (data.user[r.later[u]] != u).all()


def test_records_without_the_last_20(model, data, backbone):
    """The profile at every moment equals that of a log that ended 20 openings earlier."""
    wanted = data.rows("D")
    earlier = {i: p.count.copy() for _, i, p in replay(data, wanted - 20)}
    for _, i, p in Donors(data).records(OLDER).replay(data, wanted):
        if data.user[i - 20] == data.user[i] and i - 20 in earlier:
            assert np.array_equal(p.count, earlier[i - 20])


def test_smaller_sets_of_cues(data, backbone):
    for size in (6, 11):
        c = OPAC(data, backbone, Settings(drop=other_cues(size))).fit("C").correction
        assert len(c.names) == size and "vote_0.1_0.3" in c.names


def test_linear_mixture(model):
    e = model.evidence("C")
    m = LinearMixture().fit(e)
    assert abs(m.share.sum() - 1) < 1e-9 and (m.share >= 0).all()
    p = m.predict(e)
    assert np.allclose(np.where(e.ok, p[:, :-1], 0).sum(1) + p[:, -1], 1, atol=1e-6)
    w = user_weights(e.user)
    assert w @ score_candidates(e, p)[:, 2] <= w @ score_candidates(e, average(e, SOURCES))[:, 2] + 1e-6
