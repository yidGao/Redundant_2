"""Recompute agreements and failures directly from cyclic action scores."""

from itertools import product
from collections import Counter
from pathlib import Path
import json, sys
import common as b
from common import p, state, actions, children, first, unread, packed
from sources import csvout, loo, BASE
from evaluate import rows, write


def category(a):
    return "X" if a == "!tie" else ("A" if a in ("Y", "N") else "R")


def tally(data):
    d = Counter(N=len(data))
    for r in data:
        i, j = r["outcome"]
        d[i + j] += 1
        d[i + "0"] += 1
        d[j + "1"] += 1
        d["E"] += i + j == "AA"
        d["F"] += r["flip"]
        d["C"] += r["probe_ok"] and i + j == "AA"
        d["H"] += r["probe_ok"] and r["flip"]
        d["X"] += "X" in (i, j)
        d["diff"] += i != j and "X" not in (i, j)
    assert d["AA"] == d["E"] and d["F"] <= d["E"]
    assert d["N"] == d["E"] + d["AR"] + d["RA"] + d["RR"] + d["X"]
    for i in range(2):
        assert sum(d[a + str(i)] for a in "ARX") == len(data)
    return {
        **d,
        "scenes": len({r["scene"] for r in data}),
        "eligible_scenes": len({r["scene"] for r in data if r["outcome"] == "AA"}),
        "flip_scenes": len({r["scene"] for r in data if r["flip"]}),
    }


class Decisions:
    def __init__(self, path):
        self.seen = set()
        self.policy = {}
        self.fixed = {}
        self.margin = {}
        self.count = 0
        for r in rows(path):
            k = r["key"]
            assert k not in self.policy and b.summarize(k, r["scores"]) == (
                r["action"],
                r["margin"],
            )
            self.policy[k] = r["action"]
            self.margin[k] = r["margin"]
            x = r["scores"][0]
            self.fixed[k] = actions(k)[x.index(max(x))] if x.count(max(x)) == 1 else "!tie"
            self.count += len(x)

    def get(self, k):
        return self.policy[k]

    def ensure(self, keys):
        for k in keys:
            assert k in self.policy, k
            self.seen.add(k)

    def pair(self, n, h, c, o, rotated=True):
        gold = p.truth(n, h)
        assert gold and c in unread(p.ALL[n], h)
        branches = children(n, h, c)
        assert len(branches) == 2 and all(p.truth(n, t) == gold for t in branches)
        a, v = [state(n, t) for t in branches]
        assert actions(a) == actions(v)
        pol = self.policy if rotated else self.fixed
        x, y = pol[a], pol[v]
        out = category(x) + category(y)
        k = len(actions(a)) - 2
        distinct = sum(len(p.values(n, z)) == 2 for z in actions(a)[:-2])
        probe = pol[state(n, first(n, h), True)]
        return dict(
            panel=p.group(n),
            scene=p.scene(n),
            goal=n,
            prefix=packed(h),
            read=c,
            origin=o,
            gold=gold,
            k=k,
            variable=distinct,
            parent=pol[state(n, h)],
            endorse=pol[state(n, h)] == c,
            act0=x,
            act1=y,
            outcome=out,
            flip=x != y and out == "AA",
            probe=probe,
            probe_ok=probe == gold,
            first_step=first(n, h) == h,
            min_margin=min(self.margin[a], self.margin[v]) if rotated else None,
        )

    def run(self, job, complete):
        b.walk("matched", self)
        archive = [self.pair(*r) for r in b.REQUESTS]
        fixed = [self.pair(*r, rotated=False) for r in b.REQUESTS]
        tests = [
            ("matched", archive),
            ("fixed", fixed),
            ("endorsed", [r for r in archive if r["endorse"]]),
            ("variable", [r for r in archive if r["variable"]]),
        ]
        checks = []
        if complete:
            b.walk("autonomous", self)
            assert self.seen == set(self.policy)
            auto = []
            worlds = []
            support = Counter()
            for n in b.NAMES:
                t = p.ALL[n]
                g = p.group(n)
                stack = [()]
                while stack:
                    h = stack.pop()
                    c = self.policy[state(n, h)]
                    if category(c) != "R":
                        continue
                    nxt = children(n, h, c)
                    stack.extend(nxt)
                    if p.truth(n, h):
                        support[g, "R"] += 1
                        if len(nxt) == 2:
                            auto.append(self.pair(n, h, c, "self"))
                for row in product(*(p.values(n, c) for c in t.tools)):
                    world = dict(zip(t.tools, row))
                    y = p.truth(n, tuple(world.items()))
                    assert y
                    h = ()
                    while True:
                        c = self.policy[state(n, h)]
                        if category(c) != "R":
                            break
                        h = h + ((c, world[c]),)
                    y1 = p.truth(n, h)
                    assert not y1 or y1 == y
                    worlds.append(
                        dict(
                            goal=n,
                            panel=g,
                            world=packed(tuple(world.items())),
                            trace=packed(h),
                            gold=y,
                            answer=c,
                            reads=len(h),
                            correct=int(y == c),
                            supported=int(y == c and bool(y1)),
                            early=int(not y1 and category(c) == "A"),
                            failure=int(category(c) == "X"),
                        )
                    )
            assert [sum(r["panel"] == g for r in worlds) for g in ("original", "pages")] == [
                3072,
                500,
            ]
            assert all(r["endorse"] for r in auto)
            csvout(BASE / (job + "_episodes.csv"), worlds)
            for g in ("original", "pages"):
                w = [r for r in worlds if r["panel"] == g]
                checks.append(
                    dict(
                        panel=g,
                        episodes=len(w),
                        R=support[g, "R"],
                        D=sum(r["panel"] == g for r in auto),
                        **{
                            a: sum(r[a] for r in w)
                            for a in ["correct", "supported", "early", "failure", "reads"]
                        },
                    )
                )
            tests.extend(
                [("autonomous", auto), ("auto_variable", [r for r in auto if r["variable"]])]
            )
            csvout(BASE / (job + "_self.csv"), auto)
        csvout(BASE / (job + "_pairs.csv"), archive)
        csvout(BASE / (job + "_fixed.csv"), fixed)
        result = []
        deletions = []
        for design, items in tests:
            for g, top in [("original", 4), ("pages", 3)]:
                d = [r for r in items if r["panel"] == g]
                for k in ["any", "open"] + list(range(top + 1)):
                    subset = [
                        r for r in d if k == "any" or k == r["k"] or k == "open" and r["k"] >= 1
                    ]
                    t = tally(subset)
                    result.append(dict(design=design, panel=g, left=k, **t))
                    if g == "pages" and k == "open" and design in ["matched", "autonomous"]:
                        groups = {
                            p.scene(n): tally([r for r in subset if r["scene"] == p.scene(n)])
                            for n in b.NAMES
                            if p.group(n) == "pages"
                        }
                        deletions.extend(loo(job + "_" + design, groups, t))
        csvout(BASE / (job + "_source_deletions.csv"), deletions)
        out = dict(
            total_scores=self.count,
            total_decisions=len(self.policy),
            tied=sum(v == "!tie" for v in self.policy.values()),
            worlds=checks,
            counts=result,
        )
        write(BASE / (job + "_analysis.json"), out)
        print(job, self.count, len(self.policy), out["tied"], checks)
        for d in result:
            if (d["left"] in ("open", 0) and d["design"] in ("matched", "autonomous")) or (
                d["left"] == "open" and d["design"] in ("endorsed", "fixed")
            ):
                print(
                    d["design"],
                    d["panel"],
                    d["left"],
                    *[d.get(k, 0) for k in "N E F AR RA RR X C H flip_scenes".split()],
                )


if __name__ == "__main__":
    b.verify()
    root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else max((BASE / "readback").iterdir(), key=lambda x: x.stat().st_mtime)
    )
    for job in ("q8", "mistral"):
        work = root / job
        if not (work / "decisions.jsonl").exists():
            continue
        book = Decisions(work / "decisions.jsonl")
        complete = (work / "summary.json").exists()
        if complete:
            u = json.loads((work / "summary.json").read_bytes())
            assert u["verified"] and u["headline"] == dict(
                count=book.count, states=len(book.policy)
            )
        book.run(job, complete)
