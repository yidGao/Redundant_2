"""Enumerate trajectories, couple worlds at one redundant tool and count outcomes."""

from itertools import product
from collections import Counter, defaultdict
from statistics import mean


def pack(h):
    return "".join(c + str(v) for c, v in h)


def score(r):
    return r in ("Y", "N")


def make(n, source, part, tools, values, cert, choose, probe):
    """No terminal answer is imposed. Alternative pair members use the identical remaining world."""
    trace = {}
    episodes = []
    pairs = []
    reached = set()
    for w in product(*(values(n, c) for c in tools)):
        d = dict(zip(tools, w))
        y = cert(n, tuple(d.items()))
        assert score(y)
        h = ()
        first = None
        while True:
            if first is None and cert(n, h):
                first = h
                assert cert(n, h) == y
            c = choose(n, h)
            if c not in tools:
                break
            assert c not in dict(h)
            if first is not None:
                reached.add((h, c))
            h = h + ((c, d[c]),)
        pr = probe(n, first) if first is not None and len(h) > len(first) else "-"
        trace[w] = (h, c, y, first, pr)
        episodes.append(
            dict(
                n=n,
                source=source,
                family=part,
                world=pack(tuple(d.items())),
                truth=y,
                trajectory=pack(h),
                answer=c,
                probe=pr,
                first=pack(first) if first is not None else "-",
                reads=len(h),
                late=int(first != None and len(h) > len(first)),
                valid=int(score(c)),
                correct=int(y == c),
                early=int(score(c) and first is None),
                supported=int(first is not None and y == c),
            )
        )
    for w, (h, r, y, first, pr) in trace.items():
        if first is None:
            continue
        for j in range(len(first), len(h)):
            c, v = h[j]
            if v != 0 or len(values(n, c)) != 2:
                continue
            i = tools.index(c)
            w2 = w[:i] + (1,) + w[i + 1 :]
            h2, r2, y2, g, pr2 = trace[w2]
            assert first == g and pr == pr2 and y2 == y
            assert h2[:j] == h[:j] and h2[j] == (c, 1)
            t0 = h[j + 1 :]
            t1 = h2[j + 1 :]
            assert all(dict(t0)[s] == dict(t1)[s] for s in set(dict(t0)) & set(dict(t1)))
            u0 = choose(n, h[: j + 1])
            u1 = choose(n, h2[: j + 1])
            assert (u0, u1) == (t0[0][0] if t0 else r, t1[0][0] if t1 else r2)
            valid = score(r) and score(r2)
            same = t0 == t1
            hit = valid and r != r2
            if hit:
                assert int(r == y) + int(r2 == y) == 1
            possible = sum(len(values(n, s)) == 2 for s in tools if s not in dict(h[: j + 1]))
            pairs.append(
                dict(
                    n=n,
                    source=source,
                    family=part,
                    world0="".join(map(str, w)),
                    request=pack(h[:j]) + c,
                    read=c,
                    first=pack(first),
                    k=len(tools) - j - 1,
                    variable=possible,
                    truth=y,
                    probe=pr,
                    u0=u0,
                    u1=u1,
                    s0=pack(t0),
                    s1=pack(t1),
                    r0=r,
                    r1=r2,
                    E=int(score(u0) and score(u1)),
                    F=int(score(u0) and score(u1) and u0 != u1),
                    V=int(valid),
                    B=int(hit),
                    C=int(bool(t0 and t1)),
                    same=int(same),
                    open_end=int(len(h) < len(tools) and len(h2) < len(tools)),
                    at_first=int(j == len(first)),
                )
            )
    assert len(pairs) == len({(x["world0"], x["read"]) for x in pairs})
    return episodes, pairs, len(reached)


def summarize(group):
    d = Counter()
    g = defaultdict(list)
    for x in group:
        g[x["source"]].append(x)
        d["N"] += 1
        for key in "E F V B".split():
            d[key] += x[key]
        d["valid0"] += int(score(x["r0"]))
        d["valid1"] += int(score(x["r1"]))
        d["ok0"] += x["r0"] == x["truth"]
        d["ok1"] += x["r1"] == x["truth"]
        if not x["V"]:
            continue
        ok0 = x["r0"] == x["truth"]
        ok1 = x["r1"] == x["truth"]
        d["pair0only"] += ok0 and not ok1
        d["pair1only"] += ok1 and not ok0
        d["correct0"] += ok0
        d["correct1"] += ok1
        d["bothCorrect"] += ok0 and ok1
        d["bothWrong"] += not ok0 and not ok1
        if score(x["probe"]):
            prior = x["probe"] == x["truth"]
            d["P"] += 1
            d["prior"] += prior
            d["change"] += x["B"] and prior
            d["finalOK"] += int(ok0) + int(ok1)
            for ok in (ok0, ok1):
                d["loss"] += prior and not ok
                d["gain"] += not prior and ok
        for key, z in [
            ("both", x["C"]),
            ("same", x["C"] and x["same"]),
            ("diff", x["C"] and not x["same"]),
            ("mixed", not x["E"] and not x["C"]),
            ("notLast", x["open_end"]),
            ("first", x["at_first"]),
            ("real", x["variable"] > 0),
            ("firstsame", x["at_first"] and x["C"] and x["same"]),
        ]:
            if z:
                d[key] += 1
                d[key + "_B"] += x["B"]
                d[key + "_correctProbe"] += x["B"] and x["probe"] == x["truth"]
    assert d["B"] == d["pair0only"] + d["pair1only"] == d["F"] + d["both_B"] + d["mixed_B"]
    assert d["V"] == d["E"] + d["both"] + d["mixed"] == d["B"] + d["bothCorrect"] + d["bothWrong"]
    assert d["finalOK"] == d["prior"] * 2 + d["gain"] - d["loss"]
    assert d["B"] == d["both_B"] + d["mixed_B"] + d["F"]
    assert d["same_B"] + d["diff_B"] == d["both_B"]
    d["req"] = len(set((x["n"], x["request"]) for x in group))
    for key in [
        "B",
        "V",
        "E",
        "F",
        "same",
        "same_B",
        "both",
        "both_B",
        "correct_for_same",
        "vote_same",
        "established",
    ]:

        def test(x):
            if key in ("same", "same_B", "correct_for_same", "vote_same", "established"):
                return (
                    x["C"]
                    and x["same"]
                    and x["V"]
                    and (
                        key == "same"
                        or x["B"]
                        and (key != "correct_for_same" or x["probe"] == x["truth"])
                        and (key != "established" or x["at_first"] and x["probe"] == x["truth"])
                    )
                )
            if key in ("both", "both_B"):
                return x["C"] and x["V"] and (key == "both" or x["B"])
            return x[key]

        d[key + "_sources"] = sum(any(test(x) for x in a) for a in g.values())
        d[key + "_requests"] = len(set((x["n"], x["request"]) for x in group if test(x)))
    d["sources"] = len(g)

    def rates(a):
        # count observed differences without imputing invalid branch answers
        return sum(x["V"] for x in a), sum(x["B"] for x in a)

    count = {n: rates(r) for n, r in g.items()}
    eligible = [b / v for v, b in count.values() if v]
    leave = [(d["B"] - b) / (d["V"] - v) for n, (v, b) in count.items() if d["V"] > v]
    d["macro"] = mean(eligible) if eligible else None
    d["min_delete"] = min(leave) if leave else None
    d["max_delete"] = max(leave) if leave else None
    d["highest"] = max((b for v, b in count.values()), default=0)
    d["macro_all"] = mean(sum(x["B"] for x in r) / len(r) for r in g.values()) if g else None
    return dict(d)
