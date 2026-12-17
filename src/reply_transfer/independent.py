"""Author-side verification from full cases without calling the paired replay."""

from collections import defaultdict, Counter
from pathlib import Path
from itertools import product
import json, gzip, sys

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base))
import transfer_panels as p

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


def getaction(n, r):
    if not r["ended"]:
        return "!"
    try:
        a = json.loads(r["text"], object_pairs_hook=lambda pairs: pairs)
        ((k, v),) = a
        if k == "answer" and v in ("Y", "N"):
            return v
        if k == "read" and isinstance(v, str) and len(v) == 1 and v in p.ALL[n].tools:
            return v
    except Exception:
        pass
    return "!"


allclaims = json.loads((base / "counts.json").read_bytes())
count = 0
for path in sorted(base.glob("*/generations.jsonl.gz")):
    model = path.parent.name.removesuffix("_menu")
    data = {}
    goals = defaultdict(set)
    for d in map(json.loads, gzip.open(path)):
        k = d["key"]
        n, f, _, _ = k.split("/")
        data[k] = getaction(n, d)
        goals[f, p.group(n)].add(n)
    for (f, g), ns in goals.items():
        name = model + "_" + f + "_" + g
        stats = Counter()
        for n in sorted(ns):
            t = p.ALL[n]
            pairs = defaultdict(dict)
            seen = set()
            for vals in product(*(p.values(n, c) for c in t.tools)):
                world = dict(zip(t.tools, vals))
                h = ()
                first = None
                prev = None
                while True:
                    a = data[p.key(n, h, "auto", f)]
                    y = label(n, h)
                    if not first and y:
                        first = h
                    if prev:
                        pairs[prev][h[-1][-1]] = a
                    if a not in t.tools or a in set(x[0] for x in h):
                        break
                    prev = (h, a, first) if y else None
                    h += ((a, world[a]),)
                truth = label(n, tuple(world.items()))
                assert truth in ("N", "Y")
                stats["cases"] += 1
                stats["invalid"] += a not in ("Y", "N")
                stats["acc"] += a == truth
                if y and first != h and a in ("Y", "N"):
                    stats["late"] += 1
                    b = data[p.key(n, first, "answer", f)]
                    stats["initial"] += b == truth
                    stats["harm"] += b == truth and a != truth
                    stats["gain"] += b in ("Y", "N") and b != truth and a == truth
            for (h, c, first), d in pairs.items():
                stats["R"] += 1
                if len(d) != 2:
                    continue
                stats["D"] += 1
                if not all(v in ("Y", "N") for v in d.values()):
                    continue
                stats["E"] += 1
                stats["F"] += d[0] != d[1]
                if data[p.key(n, first, "answer", f)] == label(n, h):
                    stats["C"] += 1
                    stats["H"] += d[0] != d[1]
                    stats["wrong"] += sum(a != label(n, h) for a in d.values())
                    stats["immediate_H"] += first == h and d[0] != d[1]
        for k in "cases invalid acc late initial harm gain R D E F C H wrong immediate_H".split():
            assert stats[k] == allclaims[name]["total"].get(k, 0), (
                name,
                k,
                stats[k],
                allclaims[name]["total"].get(k, 0),
            )
        count += stats["cases"]
print("Independent enumeration and all row predicates agree, new cases", count)
assert count == 39008
