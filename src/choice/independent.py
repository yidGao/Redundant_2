"""Audit choices by assigning scores by displayed position and reconstructing every complete world."""

import sys, csv, json
from itertools import product
from pathlib import Path

BASE = Path(__file__).resolve().parent
ordered = "order" in sys.argv
if ordered:
    sys.path.insert(0, str(BASE.parent / "reordered"))
import panels as p
from evaluate import rows

goldcheck = {
    "001": lambda rank, x: rank <= 5 and x == False,
    "002": lambda age, y: age is not None and age < 18 and y == True,
    "003": lambda x: x > 170,
    "004": lambda x: x == 1 or x == 2,
    "005": lambda x: x.upper() == "BROOKLYN",
    "006": lambda x: x == "t",
    "007": lambda height, agility: height > 6 and agility > 90,
    "008": lambda x: x > 500,
    "009": lambda x: x > 5,
    "010": lambda x: x == 1,
    "012": lambda x: x == "Y",
    "013": lambda x: x != None,
    "014": lambda x: x > 10,
    "018": lambda x: x > 0.5,
    "020": lambda x: x > 1e6,
    "021": lambda x: x == "No",
    "022": lambda x: x == "t",
    "026": lambda x: x > 15,
    "027": lambda rate, pay: rate > 9 and pay == "Ewallet",
    "030": lambda x: x == "Python",
    "031": lambda x: x == 1,
    "032": lambda x: x > 100000,
    "033": lambda x: x == "Yes",
    "064": lambda x: x == 1,
}


def native_label(i, v):
    if i in ["008", "009"]:
        return not any(v)
    if i == "003":
        return sum(v) > len(v) / 2
    if i in ["004", "006", "010", "012", "013", "018", "022", "030", "064"]:
        return all(v)
    return any(v)


for i, x in p.NATIVE.items():
    t = p.PAGES["full" + i]
    v = [
        goldcheck[i](*[row[c] for c in t.fields]) if "rows" in x else row["satisfies"]
        for row in t.rows
    ]
    assert v == t.ok, (i, t.fields)
    assert native_label(i, v) == x["silver_answer"]
for n, t in p.TASKS.items():
    for w in t.worlds:
        b = [p.bit(w, c) for c in t.keys]
        if t.family == "route":
            num = sum(b[1 + 3 * b[0] : 4 + 3 * b[0]])
        elif t.family == "pairs":
            num = sum(all(b[j : j + 2]) for j in range(0, 6, 2))
        else:
            num = sum(b[:3]) if any(b[:3]) else sum(b[3:])
        assert (num >= t.k if t.positive else num < t.k) == t.goal(w)


def label(n, h):
    t = p.ALL[n]
    if n in p.TASKS:
        labels = {t.goal(w) for w in t.worlds if all(p.bit(w, c) == v for c, v in h)}
        return "NY"[labels.pop()] if len(labels) == 1 else None
    xs = [
        goldcheck[t.id[:3]](*r) if "rows" in t.x else r[1]
        for c, v in h
        for r in json.loads(t.cards[c][v])
    ]

    def fun(z):
        if n.startswith("quota"):
            return sum(z) >= 3 if n[-1] == "p" else sum(z) < 3
        return native_label(t.id[:3], z)

    a, b = [fun(xs + [tval] * (t.total - len(xs))) for tval in [False, True]]
    return "NY"[a] if a == b else None


from functools import lru_cache

label = lru_cache(None)(label)

import common as b


def compute(path):
    policy = {}
    fixed = {}
    for r in rows(path):
        n, h, mode = b.split(r["key"])
        options = list(c for c in p.ALL[n].tools if mode != "probe" and c not in dict(h)) + [
            "Y",
            "N",
        ]
        z = {action: [] for action in options}
        for line in r["scores"]:
            assert len(options) == len(line)
            for option, v in zip(options, line):
                z[option].append(v)
            options = options[1:] + options[:1]
        v = {c: sum(arr) for c, arr in z.items()}

        def best(v):
            w = [a for a in v if v[a] == max(v.values())]
            return w[0] if len(w) == 1 else "!tie"

        assert best(v) == r["action"]
        assert (n, h, mode) not in policy
        policy[n, h, mode] = best(v)
        fixed[n, h, mode] = best({a: d[0] for a, d in z.items()})
    return policy, fixed


def check(job, root):
    policy, fixed = compute(root / job / "decisions.jsonl")
    reached = set()
    worlds = 0

    def verify_one(n, h, c, row, book):
        y = label(n, h)
        assert y and y == row["gold"] and c not in dict(h)
        earliest = next(h[:i] for i in range(len(h) + 1) if label(n, h[:i]))
        assert book[n, earliest, "probe"] == row["probe"]
        assert book[n, h, "choose"] == row["parent"]
        answers = []
        for v in (0, 1):
            a = h + ((c, v),)
            assert label(n, a) == y
            x = book[n, a, "choose"]
            assert x == row["act" + str(v)]
            answers.append(x)
        assert (set(answers) == {"Y", "N"}) == (row["flip"] == "True")
        assert len(p.ALL[n].tools) - 1 - len(h) == int(row["k"])

    for n in b.NAMES:
        t = p.ALL[n]
        for values in product(*(p.values(n, c) for c in t.tools)):
            w = dict(zip(t.tools, values))
            h = ()
            while True:
                x = policy[n, h, "choose"]
                if x in ("Y", "N", "!tie"):
                    break
                assert x in t.tools and x not in dict(h)
                if label(n, h) and len(p.values(n, x)) == 2:
                    reached.add((n, h, x))
                h = h + ((x, w[x]),)
            worlds += 1
    assert worlds == (2000 if ordered else 3572)
    key = lambda r: (r["goal"], p.unpack(r["prefix"]), r["read"])
    name = job + ("_order_pairs.csv" if ordered else "_self.csv")
    auto = [r for r in csv.DictReader((BASE / name).open()) if not ordered or r["order"] != "0"]
    assert len(auto) == len(reached) and {key(r) for r in auto} == reached
    for row in auto:
        verify_one(*key(row), row, policy)
    if not ordered:
        for name, book in [("pairs", policy), ("fixed", fixed)]:
            records = list(csv.DictReader((BASE / (job + "_" + name + ".csv")).open()))
            assert len(records) == len(b.REQUESTS) and {key(r) for r in records} == {
                (n, h, c) for n, h, c, k in b.REQUESTS
            }
            for row in records:
                verify_one(*key(row), row, book)
    wits = [
        (r["scene"], r["prefix"], r["read"])
        for r in auto
        if int(r["k"]) > 0 and r["flip"] == "True"
    ]
    assert wits == (
        []
        if job == "q8"
        else ([("018_Staff", "A1B1C1", "D")] if ordered else [("002_Titanic", "A0B0C1", "D")])
    )
    print(
        "verified",
        job,
        worlds,
        "goal worlds",
        len(policy),
        "scored states",
        len(auto),
        "interventions",
        wits,
    )


if __name__ == "__main__":
    directory = (BASE.parent / "reordered" if ordered else BASE) / "readback"
    root = max(directory.iterdir(), key=lambda x: x.stat().st_mtime)
    for j in ("q8", "mistral"):
        check(j, root)
