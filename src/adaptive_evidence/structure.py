"""Exact CPU experiment on public tasks, independent of policy inference.

Verify optimal adaptive tree cost with a second recursion over tuples of concrete worlds.
Enumerate all static permutations with an identical evidence-sufficient stopping criterion.
No sampling or model calls.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from check import fixed_order

HERE = Path(__file__).resolve().parent


def audit(task, published_truth):
    n = task.n
    names = task.tools
    N = len(published_truth)

    @lru_cache(None)
    def adaptive(worlds):
        if len({published_truth[w] for w in worlds}) == 1:
            return 0
        costs = []
        for j in range(n):
            left = tuple(w for w in worlds if (w >> j) % 2 == 0)
            right = tuple(w for w in worlds if (w >> j) % 2 == 1)
            if left and right:
                costs.append(len(worlds) + adaptive(left) + adaptive(right))
        return min(costs)

    optimal = Fraction(adaptive(tuple(range(N))), N)

    @lru_cache(None)
    def unresolved(cols):
        outcomes = {}
        for w, truth in enumerate(published_truth):
            prefix = tuple((w >> j) % 2 for j in cols)
            outcomes.setdefault(prefix, set()).add(truth)
        return sum(len(v) == 2 for v in outcomes.values()) * (N // len(outcomes))

    values = []
    for order in permutations(range(n)):
        total = sum(unresolved(tuple(sorted(order[:j]))) for j in range(n))
        values.append((total, "".join(names[j] for j in order)))
    fixed, order = min(values)
    best = Fraction(fixed, N)
    assert (best, order) == fixed_order(task)
    return dict(
        task=task.name,
        scene=task.name[:-1],
        family=task.family,
        cut=task.k,
        worlds=N,
        read_all=n,
        orders=len(values),
        best_order=order,
        adaptive=float(optimal),
        static=float(best),
        benefit=float(best - optimal),
        strict=int(optimal < best),
        random_order=float(Fraction(sum(x[0] for x in values), len(values) * N)),
    )


def avg(rows, col):
    return sum(r[col] for r in rows) / len(rows)


def describe(rows):
    return dict(
        goals=len(rows),
        scenes=len(set(r["scene"] for r in rows)),
        worlds=sum(r["worlds"] for r in rows),
        orders=sum(r["orders"] for r in rows),
        strict=sum(r["strict"] for r in rows),
        **{k: avg(rows, k) for k in ("read_all", "random_order", "static", "adaptive", "benefit")},
        relative_saved=1 - avg(rows, "adaptive") / avg(rows, "static"),
    )
