"""Independent CPU checks on all visible partial assignments. No predictions."""

import itertools
import json
import re
from tasks import TASKS, ARMS, tree, full, legal
from functools import lru_cache


def fixed_order(t):
    """Best precommitted permutation, with the same exact certificate for early stopping."""
    labels = [t.goal(w) for w in t.worlds]

    @lru_cache(None)
    def solve(seen):
        if seen == len(t.worlds) - 1:
            return (0.0, "")
        possible = {}
        for w, y in enumerate(labels):
            possible[w & seen] = possible.get(w & seen, 0) | (1 << y)
        # P(another read is required) depends on the seen subset but not its order.
        cost = sum(v == 3 for v in possible.values()) / len(possible)
        choices = []
        for i, c in enumerate(t.tools):
            if not seen & (1 << i):
                tail, order = solve(seen | (1 << i))
                choices.append((cost + tail, c + order))
        return min(choices)

    value, order = solve(0)
    assert sorted(order) == list(t.tools)
    return value, order


def independent(t, w):
    observations = dict(full(t, w))
    v = [observations[x] for x in t.keys]
    if t.family == "pairs":
        counted = [all(pair) for pair in zip(v[::2], v[1::2])]
    elif t.family == "route":
        counted = (v[1:4], v[4:])[v[0]]
    elif t.family == "backup":
        counted = v[3:] if not any(v[:3]) else v[:3]
    truth = {1: any(counted), 2: sorted(counted)[1], 3: all(counted)}[t.k]
    return sum(counted), int(truth if t.positive else not truth)


def verify():
    assert len(TASKS) == 36 and len({t.name[:-1] for t in TASKS.values()}) == 18
    total = partial = determined = 0
    prompts = set()
    costs = {}
    fixed = {}
    digits = "zero one two three".split()
    for n, t in TASKS.items():
        assert sorted(t.keys) == list(t.tools)
        for a in ARMS:
            text = t.prompt(a, ())
            assert text not in prompts
            prompts.add(text)
        tab = dict(re.findall(r"^(\d) -> ([NY])$", t.guide("table"), re.M))
        assert len(tab) == 4
        prose = re.findall(r"Answer ([YN]) for a count of ([^.]+)", t.guide("rule"))
        rule = {}
        for label, d in prose:
            for word in re.split(", | or ", d):
                i = digits.index(word)
                assert i not in rule
                rule[i] = label
        assert len(rule) == 4
        tr = tree(n)
        labels = []
        for w in t.worlds:
            count, label = independent(t, w)
            assert label == t.goal(w) and count == t.count(w)
            assert rule[count] == tab[str(count)] == "NY"[label]
            assert TASKS[n[:-1] + ("n" if t.positive else "p")].goal(w) != label
            labels.append(label)
            total += 1
        assert set(labels) == {0, 1}
        costs[n] = tr.cost(tr.all)
        fixed[n] = fixed_order(t)
        assert 0 < costs[n] <= fixed[n][0] <= t.n
        for states in itertools.product((-1, 0, 1), repeat=t.n):
            h = tuple((c, v) for c, v in zip(t.tools, states) if v >= 0)
            mask = int("".join(str(max(0, x)) for x in reversed(states)), 2)
            used = int("".join("1" if x >= 0 else "0" for x in reversed(states)), 2)
            matches = [w for w in t.worlds if w & used == mask]
            s = tr.all
            for c, v in h:
                s = tr.narrow(s, c, v)
            enough = len({labels[w] for w in matches}) == 1
            assert s == sum(1 << w for w in matches) and tr.certain(s) == enough
            assert (tr.cost(s) == 0) == enough
            if not enough:
                assert tr.cost(s) == min(tr.after(s, c) for c in legal(t, h)[:-2])
            partial += 1
            determined += int(enough)
    assert total == 3072 and partial == 43740 and len(prompts) == 144
    return dict(
        tasks=len(TASKS),
        scenarios=18,
        per_arm=total,
        partial_states=partial,
        sufficient=determined,
        public_prompts=len(prompts),
        optimal_cost=costs,
        fixed_order=fixed,
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
