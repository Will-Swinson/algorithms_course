"""Test suite for the RangeQueryEngine (Fenwick + lazy segment tree +
persistent segment tree behind one interface, with time travel)."""

import random

import pytest

from src.advds.applications import RangeQueryEngine


def test_current_queries_and_stats():
    e = RangeQueryEngine([4, 8, 15, 16, 23, 42])
    assert e.sum(0, 6) == 108 and e.min(1, 4) == 8 and e.max(0, 6) == 42
    e.update(2, 1)
    e.add(3, 6, -10)
    assert [e[i] for i in range(6)] == [4, 8, 1, 6, 13, 32]
    s = e.stats(0, 6)
    assert s == {"sum": 64, "min": 1, "max": 32, "mean": 64 / 6, "count": 6}


def test_time_travel_with_tags():
    e = RangeQueryEngine([1, 2, 3, 4])
    e.tag("open")
    e.add(0, 4, 10)
    e.tag("noon")
    e.update(0, 0)
    assert e.sum_at("open", 0, 4) == 10
    assert e.sum_at("noon", 0, 4) == 50
    assert e.sum(0, 4) == 39
    assert e.min_at("noon", 0, 4) == 11 and e.max_at(e.version, 0, 4) == 14
    assert e.value_at("open", 3) == 4
    assert e.snapshot("noon") == [11, 12, 13, 14]
    assert e.diff("noon", e.version) == [(0, 11, 0)]
    assert e.value_history(0) == [(0, 1), (1, 11), (2, 0)]
    assert [msg for _, msg in e.log] == ["initial", "a[0:4] += 10", "a[0] = 0"]


@pytest.mark.parametrize("seed", range(20))
def test_random_against_list_history(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 40)
    a = [rng.randint(-50, 50) for _ in range(n)]
    e = RangeQueryEngine(a)
    history = [list(a)]
    for _ in range(80):
        if rng.random() < 0.5:
            i, v = rng.randrange(n), rng.randint(-50, 50)
            a[i] = v
            e.update(i, v)
        else:
            l = rng.randrange(n + 1)
            r = rng.randint(l, n)
            d = rng.randint(-5, 5)
            for i in range(l, r):
                a[i] += d
            e.add(l, r, d)
        history.append(list(a))
        l = rng.randrange(n)
        r = rng.randint(l + 1, n)
        assert (e.sum(l, r), e.min(l, r), e.max(l, r)) == (sum(a[l:r]), min(a[l:r]), max(a[l:r]))
    for v in rng.sample(range(len(history)), 10):
        old = history[v]
        assert e.snapshot(v) == old
        assert e.sum_at(v, 0, n) == sum(old)


def test_errors():
    e = RangeQueryEngine([1, 2])
    with pytest.raises(IndexError):
        e.update(2, 0)
    with pytest.raises(IndexError):
        e.add(1, 3, 1)
    with pytest.raises(KeyError):
        e.sum_at("missing", 0, 1)
    with pytest.raises(IndexError):
        e.sum_at(5, 0, 1)
    with pytest.raises(ValueError):
        RangeQueryEngine([])
