"""Structured choice with cyclic slot balancing. No reference is revealed in the model interface."""

from pathlib import Path
import math
from functools import lru_cache
import panels as p
from tasks import unpack, packed, unread

BASE = Path(__file__).resolve().parent
import copy
from itertools import product

PARENTS = [n for n in p.PAGES if p.group(n) == "pages"]
NAMES = []
for parent in PARENTS:
    main = p.ALL[parent]
    for j in range(1, 5):
        n = parent + "s" + str(j)
        t = copy.deepcopy(main)
        t.name = n
        for i, a in enumerate(t.tools):
            c = t.tools[(i + j) % 5]
            t.cards[a] = main.cards[c]
            t.samples[a] = main.samples[c]
        p.PAGES[n] = p.ALL[n] = t
        NAMES.append(n)
REQUESTS = []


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
    assert len(NAMES) == 96 and len(PARENTS) == 24
    total = 0
    for n in NAMES:
        base = n[:-2]
        offset = int(n[-1])
        t = p.ALL[n]
        assert t.n == 5 and set(t.tools) == set("ABCDE")
        for i in range(7):
            assert render(state(n, ()), i) == render(state(base, ()), i)
        for values in product(*(p.values(n, c) for c in t.tools)):
            h = tuple(zip(t.tools, values))
            h0 = tuple((t.tools[(i + offset) % 5], v) for i, v in enumerate(values))
            for i in range(6):
                assert p.truth(n, h[:i]) == p.truth(base, h0[:i])
            total += 1
    assert total == 2000
    return dict(roots=len(NAMES), cases=total)


def walk(block, book):
    """Expand legal reads to actual replies. Neither the evaluator nor its certificate selects an action."""
    probes = set()
    visited = set()
    if block == "matched":
        return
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
