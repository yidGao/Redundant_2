"""Independent replay. Re-label original table rows from the queries and pair finished episodes."""

from pathlib import Path
import json, csv
import collections
from statistics import mean

ROOT = Path(__file__).resolve().parent
HOLD = ROOT.parent / "heldout"
norm = lambda z: str(z).strip().casefold()
pack = lambda h: "".join(k + str(v) for k, v in h)


def label(r):
    if "scores" in r:
        n, f, h, m = r["key"].split("/")
        opts = [] if m == "probe" else [c for c in "ABCDE" if c not in h]
        opts += ["Y", "N"]
        d = collections.Counter()
        for scores in r["scores"]:
            for option, z in zip(opts, scores):
                d[option] += z
            opts = opts[1:] + opts[:1]
        a, b = d.most_common(2)
        return a[0] if a[1] != b[1] else "!tie"
    if not r["ended"]:
        return "!length"
    try:
        text = r["text"].strip()
        assert text[0] == "{"
        ((k, v),) = json.loads(text, object_pairs_hook=tuple)
        if k == "answer" and v in ("Y", "N"):
            return v
        if k == "read" and v in list("ABCDE"):
            n, fmt, h, m = r["key"].split("/")
            return v if v not in h and m == "choose" else "!unavailable"
    except Exception:
        pass
    return "!syntax"


def records(root, job):
    folder = root / "readback/complete"
    m = {}
    for r0 in map(json.loads, (folder / job / "decisions.jsonl").read_bytes().splitlines()):
        r = r0.get("data", r0)
        assert label(r) == r["action"] and r["key"] not in m
        m[r["key"]] = label(r)
    return m


def read_csv(root, k):
    with (root / "statistics" / k).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def counts(group):
    d = collections.Counter()
    d.update(T=len(group), B=sum(int(x["B"]) for x in group))
    d["nonlast"] = sum(int(x["B"]) for x in group if x["open_end"] == "1")
    d["correct"] = sum(x["truth"] == x["probe"] for x in group)
    d["probed"] = sum(x["probe"] in ["Y", "N"] for x in group)
    d["early_hit"] = sum(int(x["B"]) for x in group if x["truth"] == x["probe"])
    by = collections.defaultdict(list)
    tr = {}
    for x in group:
        by[x["source"]].append(int(x["B"]))
        token = (x["n"], x["request"], x["s0"], x["s1"])
        assert tr.get(token, int(x["B"])) == int(x["B"])
        tr[token] = int(x["B"])
    d["ut"] = len(tr)
    d["ub"] = sum(tr.values())
    d["src"] = len(by)
    d["hit_src"] = sum(any(t) for t in by.values())
    d["max_one"] = max([sum(z) for z in by.values()], default=0)
    if by:
        d["mean"] = mean(mean(z) for z in by.values())
    lo = [(d["B"] - sum(z)) / (d["T"] - len(z)) for z in by.values() if len(z) < d["T"]]
    if lo:
        d.update(lo=min(lo), hi=max(lo))
    return dict(d)


def check(root, job, fmt, tables, data):
    d = records(root, job)
    episode = read_csv(root, job + "_" + fmt + "_worlds.csv")
    pairs = read_csv(root, job + "_" + fmt + "_pairs.csv") if data["R"] else []
    by = collections.defaultdict(dict)
    for r in episode:
        by[r["n"]][r["world"][1::2]] = r
    edge = {(r["n"], r["world0"], r["read"]): r for r in pairs}
    assert len(edge) == len(pairs)
    verified = set()
    for t in tables:
        n = t["n"]
        key = t["match"]
        assert len(by[n]) == 16
        yes = (t["key"][-1].casefold() == t["claim"].casefold()) != (
            root.name == "reversed_question"
        )
        y = "Y" if yes else "N"
        for bitstring, r in by[n].items():
            path = ""
            early = "-"
            while True:
                u = d[n + "/" + fmt + "/" + path + "/choose"]
                if u not in list("ABCDE"):
                    break
                path += u + bitstring["ABCDE".index(u)]
                if u == key:
                    early = path
            assert (
                r["answer"] == u
                and r["trajectory"] == path
                and r["truth"] == y
                and r["first"] == early
            )
            for j, c in enumerate("ABCDE"):
                if (
                    bitstring[j] != "0"
                    or c == key
                    or key not in path
                    or c not in path
                    or path.index(c) < path.index(key)
                ):
                    continue
                other = by[n][bitstring[:j] + "1" + bitstring[j + 1 :]]
                i = path.index(c)
                h = path[:i]
                assert other["trajectory"].startswith(h + c + "1")
                identifier = (n, bitstring, c)
                x = edge[identifier]
                verified.add(identifier)
                assert (
                    x["request"] == h + c
                    and x["r0"] == u
                    and x["r1"] == other["answer"]
                    and x["truth"] == y
                )
                assert x["s0"] == path[i + 2 :] and x["s1"] == other["trajectory"][i + 2 :]
                assert d[n + "/" + fmt + "/" + early + "/probe"] == x["probe"]
                assert int(x["k"]) == 4 - i // 2
                assert int(x["B"]) == ({x["r0"], x["r1"]} == {"N", "Y"})
                assert int(x["F"]) == ({x["u0"], x["u1"]} == {"N", "Y"})
    assert verified == set(edge)
    strict = [
        x
        for x in pairs
        if x["s0"] and x["s0"] == x["s1"] and x["r0"] in ("Y", "N") and x["r1"] in ("Y", "N")
    ]
    counters = counts(strict)
    assert counters["T"] == data["open"].get("same", 0) and counters["B"] == data["open"].get(
        "same_B", 0
    )
    table = {t["n"]: t for t in tables}

    def seen(x):
        t = table[x["n"]]
        return any(
            z[-1].casefold() == t["claim"].casefold() for z in t["cards"]["ABCDE".index(x["read"])]
        )

    counters["neither"] = counts([x for x in strict if not seen(x)])
    counters["one"] = counts([x for x in strict if seen(x)])
    counters["answer_yes"] = counts([x for x in strict if x["truth"] == "Y"])
    counters["answer_no"] = counts([x for x in strict if x["truth"] == "N"])
    return counters


def validate():
    original = ROOT / "test.tables.jsonl"
    if original.exists():
        source = {t["id"]: t for t in map(json.loads, original.read_bytes().splitlines())}
        questions = list(map(json.loads, (ROOT / "test.jsonl").read_bytes().splitlines()))
    used = set()
    qset = set()
    titles = set()
    for r in [ROOT, HOLD]:
        ts = json.loads((r / "panel.json").read_bytes())
        d = json.loads((r / "statistics/wiki.json").read_bytes())
        for t in ts:
            assert t["src"] not in used
            used.add(t["src"])
            if "question" in t:
                assert t["question"] not in qset and (
                    not t["title"] or norm(t["title"]) not in titles
                )
                qset.add(t["question"])
                titles.add(norm(t["title"]))
            if original.exists():
                s = t["sql"]
                raw = source[t["id"]]["rows"]
                q = questions[t["idx"]]
                assert (
                    q["question"].strip() == t["question"]
                    and q["sql"] == s
                    and q["table_id"] == t["id"]
                )
                cols = [k for k, o, v in s["conds"]] + [s["sel"]]
                assert all(o == 0 for k, o, v in s["conds"])
                assert [source[t["id"]]["header"][i] for i in cols] == t["headers"]
                select = [
                    i
                    for i, row in enumerate(raw)
                    if all(norm(row[k]) == norm(v) for k, o, v in s["conds"])
                ]
                assert select == t["row_ids"][:1]
                assert len(set(t["row_ids"])) == 9
                picked = [[str(raw[u][i]).strip() for i in cols] for u in t["row_ids"]]
                idx = "ABCDE".index(t["match"])
                assert [picked[0]] == t["cards"][idx] and picked[1:] == [
                    z for i, w in enumerate(t["cards"]) if i != idx for z in w
                ]
                assert (norm(raw[select[0]][s["sel"]]) == norm(t["claim"])) == (t["gold"] == "Y")
        for job in ["q8", "mistral"]:
            for f in ["json", "balanced"]:
                k = job + "_" + f
                d[k]["audit"] = check(r, job, f, ts, d[k])
                m = d[k]["audit"]
                print(
                    len(ts),
                    k,
                    "strict",
                    m["B"],
                    m["T"],
                    "unique",
                    m["ub"],
                    m["ut"],
                    "early",
                    m["early_hit"],
                    m["correct"],
                    "open-end",
                    m["nonlast"],
                    "no-copy",
                    m["neither"]["B"],
                    m["neither"]["T"],
                )
        (r / "statistics/verified.json").write_text(
            json.dumps(d, indent=1, sort_keys=True), encoding="utf8"
        )
    assert len(used) == 480


if __name__ == "__main__":
    validate()
