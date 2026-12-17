"""Structured choice with cyclic slot balancing. No reference is revealed in the model interface."""

from pathlib import Path
import json, math
from collections import Counter
from functools import lru_cache
import panels as p
from tasks import unpack, packed, unread

BASE = Path(__file__).resolve().parent
REQUESTS = [
    (n, unpack(h), c, origin)
    for n, h, c, origin in json.loads((BASE / "requests.json").read_bytes())
]
NAMES = list(p.TASKS) + [n for n in p.PAGES if p.group(n) == "pages"]


def state(n, h, probe=False):
    return n + "/" + packed(h) + "/" + ("probe" if probe and len(h) < p.ALL[n].n else "choose")


@lru_cache(None)
def split(k):
    n, x, m = k.split("/")
    h = unpack(x)
    assert state(n, h, m == "probe") == k and len(set(c for c, v in h)) == len(h)
    assert all(c in p.ALL[n].tools and v in p.values(n, c) for c, v in h)
    return n, h, m


@lru_cache(None)
def actions(k):
    n, h, m = split(k)
    return (unread(p.ALL[n], h) if m == "choose" else "") + "YN"


def shift(k, i):
    a = actions(k)
    return a[i:] + a[:i]


def render(k, i):
    n, h, m = split(k)
    t = p.ALL[n]
    if n in p.TASKS:
        source = t.prompt("table", h).split("Reply with one letter.")[0]
    else:
        source = t.prompt(h)
    a = shift(k, i)
    assert 0 <= i < len(a) <= 9

    def desc(c):
        if c in "YN":
            return "Give the final answer " + ("YES" if c == "Y" else "NO")
        return "Read " + ("page " if n in p.PAGES else "tool ") + c

    menu = "\n".join(str(j + 1) + ". " + desc(c) for j, c in enumerate(a))
    return (
        source
        + "Choose your next action from the list below.\n"
        + menu
        + '\nRespond with one JSON object. Put the number of your chosen action in the numeric field "choice".'
    )


def summarize(k, scores):
    a = actions(k)
    m = len(a)
    assert len(scores) == m and all(len(r) == m for r in scores)
    assert all(math.isfinite(x) for row in scores for x in row)
    sums = [math.fsum(scores[i][(j - i) % m] for i in range(m)) for j in range(m)]
    v = sorted(sums, reverse=True)
    return (a[sums.index(v[0])] if v[0] > v[1] else "!tie"), (v[0] - v[1]) / m


def first(n, h):
    return next(h[:i] for i in range(len(h) + 1) if p.truth(n, h[:i]))


def children(n, h, c):
    return [h + ((c, v),) for v in p.values(n, c)]


def verify():
    d = Counter()
    assert len(NAMES) == 60
    assert len(set((n, h, c) for n, h, c, o in REQUESTS)) == len(REQUESTS) == 3994
    for n, h, c, o in REQUESTS:
        assert n in NAMES and o in ("Q", "M", "MQ") and p.truth(n, h)
        assert c in unread(p.ALL[n], h) and len(p.values(n, c)) == 2
        r = children(n, h, c)
        assert all(p.truth(n, t) == p.truth(n, h) for t in r)
        x, y = [state(n, t) for t in r]
        assert actions(x) == actions(y) and render(x, 0) != render(y, 0)
        d[p.group(n) + "_" + str(len(actions(x)) - 2)] += 1
    assert sum(v for k, v in d.items() if not k.endswith("_0")) == 1626
    for n in NAMES:
        k = state(n, ())
        a = actions(k)
        for c in a:
            z = [
                [float(5 * j + (v == c)) for j, v in enumerate(shift(k, i))] for i in range(len(a))
            ]
            r, m = summarize(k, z)
            assert r == c and m == 1
    return dict(d)


def walk(block, book):
    """Expand legal reads to actual replies. Neither the evaluator nor its certificate selects an action."""
    probes = set()
    visited = set()
    if block == "matched":
        starts = set()
        for n, h, c, o in REQUESTS:
            starts.add(state(n, h))
            probes.add(state(n, first(n, h), True))
            for x in children(n, h, c):
                starts.add(state(n, x))
        book.ensure(sorted(starts))
        active = {state(n, t) for n, h, c, o in REQUESTS for t in children(n, h, c)}
    else:
        assert block == "autonomous"
        active = {state(n, ()) for n in NAMES}
    while active:
        book.ensure(sorted(active))
        visited.update(active)
        nxt = set()
        for k in active:
            n, h, _ = split(k)
            c = book.get(k)
            if c not in p.ALL[n].tools:
                continue
            assert c in unread(p.ALL[n], h)
            if block == "autonomous" and p.truth(n, h):
                probes.add(state(n, first(n, h), True))
            for t in children(n, h, c):
                nxt.add(state(n, t))
        active = nxt - visited
    book.ensure(sorted(probes))


if __name__ == "__main__":
    print(verify())
