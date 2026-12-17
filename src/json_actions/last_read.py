"""Exploratory last-observation pairs. Traverse only autonomous states reachable from an empty history."""

from pathlib import Path
import json
from study import statuses, records, known
from json_policy import ALL, EXTRA, TASKS, ARMS, makekey, packed
from tasks import legal, state_key, bit

HERE = Path(__file__).resolve().parent


def probes(names, arm, action, forced=None):
    for n in names:
        t = ALL[n]
        stack = [()]
        while stack:
            h = stack.pop()
            c = action(t, arm, h)
            if c not in t.tools:
                continue
            assert c in legal(t, h)
            children = [h + ((c, i),) for i in (0, 1)]
            stack.extend(children)
            if not known(n, h):
                continue
            ends = [action(t, arm, y) for y in children]
            ok = all(x in "YN" for x in ends)
            # Every completion of the parent's observation history has one label.
            truths = {t.goal(w) for w in t.worlds if all(bit(w, x) == v for x, v in h)}
            assert len(truths) == 1
            gold = "NY"[truths.pop()]
            mark = ok and ends[0] != ends[1]
            if mark:
                assert sum(x == gold for x in ends) == 1
            out = dict(
                goal=n,
                guide=arm,
                history=packed(h),
                tool=c,
                gold=gold,
                ends=ends,
                eligible=ok,
                flip=mark,
            )
            if forced and ok:
                fixed = [forced(t, arm, y) for y in children]
                out.update(
                    fixed=fixed,
                    fixed_valid=all(x in "YN" for x in fixed),
                    same_flip=mark and ends == fixed,
                )
            yield out


def count(data):
    fields = {
        "read": lambda x: True,
        "eligible": lambda x: x["eligible"],
        "flip": lambda x: x["flip"],
        "fixed_valid": lambda x: x.get("fixed_valid", False),
        "same_flip": lambda x: x.get("same_flip", False),
    }
    d = {}
    for k, test in fields.items():
        v = [x for x in data if test(x)]
        assert len(v) == len({(x["goal"], x["guide"], x["history"], x["tool"]) for x in v})
        d[k] = len(v)
        d[k + "_goals"] = len(set(x["goal"] for x in v))
        d[k + "_scenes"] = len(set(x["goal"][:-1] for x in v))
        d[k + "_structures"] = len(set(ALL[x["goal"]].family for x in v))
    return d


def one(names, action, forced=None):
    d = {}
    for a in ARMS:
        rows = list(probes(names, a, action, forced))
        d[a] = {"all": count(rows), "requests": rows}
        for f in sorted(set(ALL[n].family for n in names)):
            d[a][f] = count([r for r in rows if ALL[r["goal"]].family == f])
        if set(names) == set(TASKS):
            for label, index in [("first", 0), ("second", 1)]:
                d[a][label] = count([r for r in rows if ALL[r["goal"]].scene // 3 == index])
    return d


def from_letters(path):
    vals = {r["key"]: r["scores"] for r in records(path)}

    def act(t, a, h):
        return max(legal(t, h), key=vals[state_key(t, a, h)].__getitem__)

    return one(TASKS, act)


def from_json(names, values):
    return one(
        names,
        lambda t, a, h: values[makekey(t.name, a, h)],
        lambda t, a, h: values[makekey(t.name, a, h, "answer")],
    )


def compute(base=HERE):
    original = base.parent / "adaptive_evidence"
    d = {}
    for m in ("qwen8", "qwen32", "mistral"):
        for suffix in ("", "_action"):
            d[m + suffix] = from_letters(original / (m + suffix) / "scores.jsonl.gz")
        if m == "mistral":
            continue
        data = statuses(records(base / m / "generations.jsonl.gz"))
        for label, names in [("original", TASKS), ("new", EXTRA)]:
            d[m + "_" + label] = from_json(names, data)
    return d


def show(d):
    for condition, analysis in d.items():
        print(condition)
        for a in ("table", "rule"):
            x = analysis[a]["all"]
            print(
                a,
                "reads, eligible, flips, same flips, eligible and affected goals / scenes / structures:",
                *(
                    x[k]
                    for k in (
                        "read",
                        "eligible",
                        "flip",
                        "same_flip",
                        "eligible_goals",
                        "flip_goals",
                        "eligible_scenes",
                        "flip_scenes",
                        "eligible_structures",
                        "flip_structures",
                    )
                ),
            )


if __name__ == "__main__":
    result = compute()
    show(result)
    assert result == json.loads((HERE / "last_read.json").read_bytes())
    print("All terminal pairs matched")
