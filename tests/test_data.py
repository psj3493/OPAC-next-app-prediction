import numpy as np

from opac.alter import alter, only_users, with_records
from opac.data import build_dataset


def test_split_is_chronological(data):
    for rows in data.user_slices().values():
        assert (np.diff(data.stage[rows]) >= 0).all()
        assert (np.diff(data.time[rows]) >= 0).all()
    share = np.bincount(data.stage) / len(data.stage)
    assert np.allclose(share, [.5, .1, .1, .1, .2], atol=.05)


def test_next_app_is_never_the_current_app_and_never_in_the_input(data):
    assert (data.next_app != data.current).all()
    rows = np.flatnonzero(np.diff(data.user) == 0)
    follows = data.time[rows + 1] > data.time[rows]
    assert follows.all()


def test_sessions_do_not_cross_stages(log):
    for s in np.unique(log.session):
        stage = log.stage[log.session == s]
        assert len(np.unique(stage[stage >= 0])) <= 1


def test_clean_records_give_the_original_queries(log, data):
    d = with_records(log, alter(log, "clean"), "D")
    q, o = d.rows("D"), data.rows("D")
    for k in ("user", "time", "inputs", "seconds", "next_app", "session_len"):
        assert np.array_equal(getattr(d, k)[q], getattr(data, k)[o]), k


def test_altered_records_never_show_the_future(log):
    popularity = log.popularity()
    for kind, rate in (("noise", .2), ("missing", .3), ("swap", .5), ("zero", 0)):
        altered = alter(log, kind, rate, 1, popularity)
        d = with_records(log, altered, "D")
        q = d.rows("D")
        assert np.array_equal(d.next_app[q], build_dataset(log).next_app[build_dataset(log).rows("D")])
        for rows in d.user_slices().values():
            at = rows[d.is_query[rows]]
            records = rows[d.is_record[rows]]
            for i in at[:20]:
                visible = records[records < i]
                assert (d.time[visible] <= d.time[i]).all(), kind


def test_only_users(data):
    keep = np.zeros(data.n_users, bool)
    keep[[1, 3]] = True
    d = only_users(data, keep)
    assert set(np.unique(d.user)) == {1, 3} and d.n_users == data.n_users
