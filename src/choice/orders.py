"""CPU verification of autonomous page reassignments, including the identity."""

from pathlib import Path
from itertools import product
import sys, json, csv

BASE = Path(__file__).resolve().parent
P = BASE.parent / "reordered"
sys.path.insert(0, str(P))
from analysis_open import b, p, Decisions, category, children, packed, state
from sources import csvout
from decision_changes import compare

assert Path(b.__file__).resolve().parent == P and b.verify()["cases"] == 2000


def analyze(job, folder):
    book = Decisions(folder / job / "decisions.jsonl")
    b.walk("autonomous", book)
    assert book.seen == set(book.policy)
    verdict = json.loads((folder / job / "summary.json").read_bytes())
    assert verdict == dict(verified=True, headline=dict(count=book.count, states=len(book.policy)))
    tr = []
    pairs = []
    for n in b.NAMES:
        t = p.ALL[n]
        stack = [()]
        j = int(n[-1])
        origin = n[:-2]
        while stack:
            h = stack.pop()
            c = book.policy[state(n, h)]
            if category(c) != "R":
                continue
            ns = children(n, h, c)
            stack.extend(ns)
            if p.truth(n, h) and len(ns) == 2:
                r = book.pair(n, h, c, "self")
                if r["flip"] and r["k"] > 0:
                    print(
                        "witness",
                        job,
                        n,
                        r["prefix"],
                        r["read"],
                        r["act0"],
                        r["act1"],
                        r["probe_ok"],
                        r["first_step"],
                        r["variable"],
                    )
                pairs.append({k: str(v) for k, v in dict(r, order=j).items()})
        for vs in product(*(p.values(n, c) for c in t.tools)):
            world = dict(zip(t.tools, vs))
            gold = p.truth(n, tuple(world.items()))
            orig = {t.tools[(i + j) % 5]: v for i, v in enumerate(vs)}
            assert gold == p.truth(origin, tuple(orig.items()))
            h = ()
            while True:
                c = book.policy[state(n, h)]
                if category(c) != "R":
                    break
                h = h + ((c, world[c]),)
            tr.append(
                dict(
                    order=j,
                    goal=origin,
                    original=packed(tuple(sorted(orig.items()))),
                    trace=packed(h),
                    ans=c,
                    gold=gold,
                    correct=int(gold == c),
                    fail=int(c == "!tie"),
                    early=int(not p.truth(n, h) and c != "!tie"),
                    supported=int(c == gold and p.truth(n, h) == gold),
                )
            )
    assert len(tr) == 2000 and len(set((r["goal"], r["original"]) for r in tr)) == 500
    identity = [
        r for r in csv.DictReader((BASE / (job + "_episodes.csv")).open()) if r["panel"] == "pages"
    ]
    full = {(r["goal"], r["world"]): r["gold"] for r in identity}
    for j in range(1, 5):
        assert {(x["goal"], x["original"]): x["gold"] for x in tr if x["order"] == j} == full
    pairs.extend(
        dict(r, order="0")
        for r in csv.DictReader((BASE / (job + "_self.csv")).open())
        if r["panel"] == "pages"
    )
    csvout(BASE / (job + "_order_pairs.csv"), pairs)
    csvout(BASE / (job + "_order_cases.csv"), tr)
    for i in range(5):
        group = [r for r in pairs if int(r["order"]) == i]
        open_ = [r for r in group if int(r["k"]) > 0]
        final = [r for r in group if int(r["k"]) == 0]

        def metrics(group):
            a = compare(group)
            return dict(
                N=len(group),
                E=sum(r["outcome"] == "AA" for r in group),
                F=a["label"],
                Switch=a["stop"],
                Tools=a["tool"],
                X=a["fails"],
                C=sum(r["outcome"] == "AA" and r["probe_ok"] == "True" for r in group),
                L=sum(r["flip"] == "True" and r["probe_ok"] == "True" for r in group),
                sources=" ".join(sorted(set(r["scene"] for r in group if r["flip"] == "True"))),
            )

        w = metrics(open_)
        e = metrics(final)
        alt = metrics([r for r in open_ if r["scene"] not in ("002_Titanic", "021_Telco")])
        y = dict(job=job, order=i, **w, E0=e["E"], F0=e["F"], E_other=alt["E"], F_other=alt["F"])
        print(" ".join(str(t) for t in y.values()))
        yield y


if __name__ == "__main__":
    folder = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else max((P / "readback").iterdir(), key=lambda x: x.stat().st_mtime)
    )
    csvout(BASE / "orders.csv", [v for j in ("q8", "mistral") for v in analyze(j, folder)])
