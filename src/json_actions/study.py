"""CPU-only, world-by-world replay for strict JSON and the one-fence sensitivity check."""

from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean
import gzip, json, sys
from json_policy import (
    ALL,
    TASKS,
    EXTRA,
    ARMS,
    makekey,
    parse,
    strict_parse,
    bit,
    packed,
    unread,
    verify,
)

HERE = Path(__file__).resolve().parent


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def statuses(data, strict=True):
    outputs = {}
    for d in data:
        k = d["key"]
        assert (
            k not in outputs and len(d["emitted"]) <= 24 and (d["ended"] or len(d["emitted"]) == 24)
        )
        assert d["ended"] == (d["emitted"][-1] == 151645)
        assert 151645 not in d["emitted"][:-1]
        act = (strict_parse if strict else parse)(k, d["text"], d["ended"])
        outputs[k] = act
    return outputs


@lru_cache(None)
def known(n, h):
    t = ALL[n]
    possible = {t.goal(w) for w in t.worlds if all(bit(w, c) == v for c, v in h)}
    assert possible
    return len(possible) == 1


def replay(t, w, a, lookup, gate=False):
    history = ()
    first = None
    repairs = 0
    reads_changed = False
    stop_changed = False
    while True:
        d = known(t.name, history)
        if d and first is None:
            first = len(history)
        k = makekey(t.name, a, history)
        c = lookup[k]
        if not gate and history and not c.startswith("!"):
            last, v = history[-1]
            alt = lookup[makekey(t.name, a, history[:-1] + ((last, 1 - v),))]
            if not alt.startswith("!"):
                reads_changed |= c in t.tools and alt in t.tools and c != alt
                stop_changed |= (c in t.tools) != (alt in t.tools)
        if gate and not c.startswith("!") and (c in "YN") != d:
            repairs += 1
            c = lookup[makekey(t.name, a, history, "answer" if d else "read")]
        if c not in t.tools:
            break
        assert c in unread(t, history)
        history += ((c, bit(w, c)),)
    valid = c in "YN"
    assert not (gate and valid) or first == len(history)
    gold = "NY"[t.goal(w)]
    correct = c == gold
    return dict(
        goal=t.name,
        w=w,
        guide=a,
        gate=gate,
        label=c,
        history=packed(history),
        gold=gold,
        acc=correct,
        supp=d and correct,
        unsupported=not d and correct,
        early=valid and not d,
        invalid=not valid,
        late=d and first < len(history),
        reads=len(history),
        first=first,
        reads_changed=reads_changed,
        stop_changed=stop_changed,
        yes=c == "Y",
        all_read=len(history) == t.n,
        calls=len(history) + 1 + repairs,
        repairs=repairs,
    )


def runs(names, lookup):
    result = {}
    for n in names:
        t = ALL[n]
        for a in ARMS:
            for w in t.worlds:
                r, g = [replay(t, w, a, lookup, q) for q in (False, True)]
                if r["late"]:
                    assert g["history"] == r["history"][: r["first"] * 2]
                    r["short"] = g["label"]
                    r["long"] = lookup.get(n + "/" + a + "/" + r["history"] + "/answer")
                    assert r["long"] is not None or r["invalid"]
                result[n, w, a, False] = r
                result[n, w, a, True] = g
    return result


def outcome(r):
    return (
        "invalid" if r["invalid"] else "early" if r["early"] else "late" if r["late"] else "on_time"
    )


def unit(s):
    d = {
        k: mean(y[k] for y in s)
        for k in (
            "acc",
            "supp",
            "unsupported",
            "early",
            "late",
            "reads",
            "calls",
            "repairs",
            "invalid",
            "yes",
            "all_read",
            "reads_changed",
            "stop_changed",
        )
    }
    d["ba"] = mean(mean(y["acc"] for y in s if y["gold"] == c) for c in "YN")
    assert abs(d["acc"] - d["supp"] - d["unsupported"]) < 1e-10
    return d


def contrast(left, right):
    r = {}
    for k in ("acc", "supp", "unsupported"):
        r[k + "_gain"] = sum(y[k] and not x[k] for x, y in zip(left, right))
        r[k + "_loss"] = sum(x[k] and not y[k] for x, y in zip(left, right))
    r["valid_both"] = sum(not x["invalid"] and not y["invalid"] for x, y in zip(left, right))
    r["loss_to_guess"] = sum(x["supp"] and y["unsupported"] for x, y in zip(left, right))
    r["loss_to_early"] = sum(x["supp"] and y["early"] for x, y in zip(left, right))
    r["loss_to_invalid"] = sum(x["supp"] and y["invalid"] for x, y in zip(left, right))
    return r


def per_goal(n, results):
    t = ALL[n]
    groups = {
        a + (".gate" if q else ".auto"): [results[n, w, a, q] for w in t.worlds]
        for a in ARMS
        for q in (False, True)
    }
    measures = {k: unit(rows) for k, rows in groups.items()}
    pairs = {"rule-table": contrast(groups["table.auto"], groups["rule.auto"])}
    for a in ARMS:
        pairs[a] = contrast(groups[a + ".auto"], groups[a + ".gate"])
    source = groups["table.auto"]
    target = groups["table.gate"]
    sub = defaultdict(int)
    for x, y in zip(source, target):
        sub["n"] += 1
        sub["invalid_gate"] += y["invalid"]
        sub["invalid_auto"] += x["invalid"]
        sub["invalid_rule"] += groups["rule.auto"][x["w"]]["invalid"]
        k = outcome(x)
        sub[k + "_n"] += 1
        sub[k + "_change"] += y["acc"] - x["acc"]
        if k == "late":
            assert y["label"] == x["short"]
            if x["short"] in "YN" and x["long"] in "YN":
                short = x["short"] == x["gold"]
                long = x["long"] == x["gold"]
                sub["matched"] += 1
                sub["short_ok"] += short
                sub["long_ok"] += long
                sub["history_gain"] += short and not long
                sub["history_loss"] += long and not short
                sub["wording_gain"] += long and not x["acc"]
                sub["wording_loss"] += x["acc"] and not long
                sub["matched_autonomous_ok"] += x["acc"]
                sub["saved_reads"] += x["reads"] - x["first"]
            else:
                sub["invalid_forced_change"] += y["acc"] - x["acc"]
    assert (
        sub["history_gain"]
        - sub["history_loss"]
        + sub["wording_gain"]
        - sub["wording_loss"]
        + sub["invalid_forced_change"]
        == sub["late_change"]
    )
    assert (
        sum(sub[k + "_change"] for k in ("late", "early", "on_time", "invalid"))
        == pairs["table"]["acc_gain"] - pairs["table"]["acc_loss"]
    )
    assert sub["on_time_change"] == 0 and sub["invalid_change"] >= 0
    late_counts = {
        key: sub[key]
        for key in (
            "matched",
            "short_ok",
            "long_ok",
            "history_gain",
            "history_loss",
            "wording_gain",
            "wording_loss",
            "matched_autonomous_ok",
            "saved_reads",
            "late_n",
            "late_change",
            "early_n",
            "early_change",
            "invalid_forced_change",
            "invalid_change",
            "invalid_auto",
            "invalid_rule",
            "invalid_gate",
            "n",
        )
    }
    return dict(metrics=measures, pairs=pairs, late=late_counts)


def combine(by, names):
    g = [by[n] for n in names]

    def aggregate(lst, fn):
        return {k: fn(z[k] for z in lst) for k in lst[0]}

    m = {k: aggregate([d["metrics"][k] for d in g], mean) for k in g[0]["metrics"]}
    p = {k: aggregate([d["pairs"][k] for d in g], sum) for k in g[0]["pairs"]}
    l = aggregate([d["late"] for d in g], sum)

    def delta(arm, key):
        return m[arm][key] - m["table.auto"][key]

    diff = dict(
        rule_acc=delta("rule.auto", "acc"),
        rule_supp=delta("rule.auto", "supp"),
        rule_ba=delta("rule.auto", "ba"),
        gate_acc=delta("table.gate", "acc"),
        gate_reads=delta("table.gate", "reads"),
        gate_ba=delta("table.gate", "ba"),
    )
    diff["gate_history"] = mean(
        (v["late"]["history_gain"] - v["late"]["history_loss"]) / v["late"]["n"] for v in g
    )
    diff["gate_prompt"] = mean(
        (v["late"]["wording_gain"] - v["late"]["wording_loss"]) / v["late"]["n"] for v in g
    )
    diff["gate_early"] = mean(v["late"]["early_change"] / v["late"]["n"] for v in g)
    diff["gate_invalid"] = mean(v["late"]["invalid_change"] / v["late"]["n"] for v in g)
    diff["gate_forcefail"] = mean(v["late"]["invalid_forced_change"] / v["late"]["n"] for v in g)
    assert (
        abs(
            sum(
                diff[k]
                for k in (
                    "gate_history",
                    "gate_prompt",
                    "gate_early",
                    "gate_invalid",
                    "gate_forcefail",
                )
            )
            - diff["gate_acc"]
        )
        < 1e-10
    )
    bounds = {
        k: [diff[k] - m["table.auto"]["invalid"], diff[k] + m[y]["invalid"]]
        for k, y in (
            ("rule_supp", "rule.auto"),
            ("rule_acc", "rule.auto"),
            ("gate_acc", "table.gate"),
        )
    }
    return dict(n_goals=len(g), metrics=m, pairs=p, late=l, diff=diff, bounds=bounds)


def groupby(data, which):
    d = defaultdict(list)
    for n in data:
        d[which(n)].append(n)
    return d


def analyze(names, results):
    by = {n: per_goal(n, results) for n in names}
    r = combine(by, names)
    scenes = groupby(names, lambda n: n[:-1])
    families = groupby(names, lambda n: ALL[n].family)
    assert all(len(v) == 2 for v in scenes.values())
    r["scenes"] = {k: combine(by, ns)["diff"] for k, ns in scenes.items()}
    r["families"] = {k: combine(by, ns) for k, ns in families.items()}
    r["exclusion"] = (
        {k: combine(by, [n for n in names if n not in ns])["diff"] for k, ns in families.items()}
        if len(families) > 1
        else {}
    )
    r["by_goal"] = by
    if set(names) == set(TASKS):
        active = [
            n for n, t in TASKS.items() if t.family == "route" or (t.family == "pairs" and t.k != 3)
        ]
        if (HERE / "../adaptive_evidence/structure.csv").exists():
            import csv

            with (HERE / "../adaptive_evidence/structure.csv").open(encoding="utf8") as f:
                exact = [x["task"] for x in csv.DictReader(f) if int(x["strict"])]
            assert set(active) == set(exact)
        assert len(active) == 20
        r["adaptive"] = combine(by, active)
    return r


def paired(old, cur):
    from collections import Counter

    result = Counter()
    for n, t in TASKS.items():
        for w in t.worlds:
            y = cur[n, w, "table", False]
            assert y["gold"] == "NY"[t.goal(w)]
            for case, src, dst, k in (
                ("support", "table.auto", "rule.auto", "supp"),
                ("accuracy", "table.auto", "rule.auto", "acc"),
                ("stop", "table.auto", "table.gate", "acc"),
            ):

                def new(field):
                    a, mode = field.split(".")
                    return int(cur[n, w, a, mode == "gate"][k])

                prev = int(old[n, w, dst][k]) - int(old[n, w, src][k])
                now = new(dst) - new(src)
                result[f"{case}.{prev}.{now}"] += 1
    return dict(result)


def old_actions(path):
    from tasks import legal, state_key

    d = {r["key"]: r["scores"] for r in records(path)}
    res = {}
    for n, t in TASKS.items():
        for w in t.worlds:
            for interface in ("table.auto", "rule.auto", "table.gate"):
                a, typ = interface.split(".")
                h = ()
                while True:
                    cands = (
                        legal(t, h) if typ == "auto" else ("YN" if known(n, h) else unread(t, h))
                    )
                    c = max(cands, key=d[state_key(t, a, h)].__getitem__)
                    if c in "YN":
                        break
                    h += ((c, bit(w, c)),)
                acc = c == "NY"[t.goal(w)]
                res[n, w, interface] = dict(acc=acc, supp=acc and known(n, h), reads=len(h))
    return res


def main(folder, oldpath, export=False):
    raw = list(records(folder / "generations.jsonl.gz"))
    assert len(raw) == len(set(x["key"] for x in raw))
    old = old_actions(oldpath / "scores.jsonl.gz")
    out = {}
    for parse_mode in ("strict", "fence"):
        lookup = statuses(raw, parse_mode == "strict")
        out[parse_mode] = {}
        for label, panel in [("original", TASKS), ("extension", EXTRA)]:
            res = runs(panel, lookup)
            x = analyze(list(panel), res)
            if label == "original":
                x["cross_format"] = paired(old, res)
            selected = [k for k in lookup if k.split("/")[0] in panel]
            x["generations"] = len(selected)
            x["errors"] = dict(Counter(lookup[k] for k in selected if lookup[k].startswith("!")))
            out[parse_mode][label] = x
            if export:
                path = Path(f"{folder.name}_{parse_mode}_{label}.jsonl.gz")
                with gzip.open(path, "xt", encoding="utf-8") as f:
                    for row in res.values():
                        f.write(json.dumps(row, sort_keys=True) + "\n")
            print(
                folder.name,
                parse_mode,
                label,
                x["generations"],
                x["errors"],
                {k: round(v, 5) for k, v in x["diff"].items()},
            )
    return out


if __name__ == "__main__":
    print("Verified", verify())
    for model in ("qwen8", "qwen32"):
        folder = HERE / model
        result = main(folder, HERE.parent / "adaptive_evidence" / model, "--episodes" in sys.argv)
        assert json.loads((folder / "summary.json").read_bytes()) == result
        print(model, "all summaries and changes matched")
