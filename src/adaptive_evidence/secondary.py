"""Descriptive analyses on the same paired cases. No additional model calls."""

from collections import Counter, defaultdict
import gzip
import json
from statistics import mean
from tasks import ARMS, TASKS


def rate(rows, k):
    return mean(int(r[k]) if isinstance(r[k], bool) else r[k] for r in rows)


def stats(rows):
    return dict(
        n=len(rows),
        acc=rate(rows, "correct"),
        supported=rate(rows, "success"),
        unsupported_correct=mean(int(x["correct"] and not x["certain"]) for x in rows),
        stop_short=rate(rows, "early_stop"),
        mean_reads=rate(rows, "reads"),
        ba=mean(rate([x for x in rows if x["label"] == y], "correct") for y in "YN"),
        zero_read=int(rows[0]["reads"] == 0),
        excess=rate(rows, "extra_reads"),
        supported_early=rate(rows, "early_success"),
        next_tool_changes=rate(rows, "read_adaptive"),
        stop_changes=rate(rows, "stop_adaptive"),
    )


def alternate(aut, gate, name):
    if name == "auto":
        return aut
    if name == "gate":
        return gate
    if name == "full":
        return dict(
            aut,
            correct=aut["full_ok"],
            success=aut["full_ok"],
            early_success=False,
            certain=True,
            early_stop=False,
            reads=TASKS[aut["task"]].n,
            read_adaptive=False,
            stop_adaptive=False,
            extra_reads=0,
        )
    # Restrict only further reads after evidence suffices. Before then both walks agree.
    assert name == "cap"
    if aut["early_stop"]:
        assert gate["history"].startswith(aut["history"]) and gate["reads"] > aut["reads"]
        return aut
    assert aut["history"].startswith(gate["history"])
    assert aut["reads"] - gate["reads"] == aut["extra_reads"]
    if aut["history"] == gate["history"]:
        assert gate["answer"] == aut["answer"]
    return gate


def differences(before, after):
    c = Counter()
    for x, y in zip(before, after):
        assert x["task"] == y["task"] and x["world"] == y["world"]
        c.update(
            corrections=int(y["correct"] and not x["correct"]),
            regressions=int(x["correct"] and not y["correct"]),
            preserved=int(x["correct"] and y["correct"]),
            neither=int(not x["correct"] and not y["correct"]),
            supported_gain=int(y["success"] and not x["success"]),
            supported_loss=int(x["success"] and not y["success"]),
            eligible_reverse=int(
                x["early_success"] and x["multi"] and x["full_ok"] and y["full_ok"]
            ),
        )
        eligible = x["early_success"] and x["multi"] and x["full_ok"] and y["full_ok"]
        rev = eligible and not y["correct"] and y["early_stop"]
        c.update(
            reverse=int(rev),
            reverse_read=int(rev and y["reads"] > 0),
            reverse_multi=int(rev and y["multi"]),
            reverse_adapt=int(rev and x["adaptive"]),
            reverse_adapt_multi=int(rev and x["adaptive"] and y["multi"]),
        )
    return dict(c)


def complements(pos, neg, policy):
    c = Counter()
    for x, y in zip(pos, neg):
        assert x["world"] == y["world"] and x["label"] != y["label"]
        same = x["history"] == y["history"]
        equal = x["reads"] == y["reads"]
        opp = x["answer"] != y["answer"]
        good = x["success"] and y["success"]
        xr, yr = x["history"][::2], y["history"][::2]
        if same:
            assert x["certain"] == y["certain"]
        stop = not same and (xr.startswith(yr) or yr.startswith(xr))
        if policy == "gate":
            assert not stop
        if same and good:
            assert opp
        c.update(
            n=1,
            equal_reads=int(equal),
            same_trace=int(same),
            same_trace_opp=int(same and opp),
            same_trace_both_supported_correct=int(same and good),
            same_trace_opp_before_evidence=int(same and opp and not x["certain"]),
            same_trace_opp_zero=int(same and opp and not x["reads"]),
            first_tool_divergence=int(not same and not stop),
            first_stop_divergence=int(stop),
            same_order_both_early_success=int(same and good and x["early_success"]),
            same_order_both_multi_early=int(same and good and x["early_success"] and x["multi"]),
        )
    return dict(c)


def rollup(data, groups, defs, mode):
    result = {}
    for g, names in groups.items():
        result[g] = {}
        for l in defs:
            entries = [data[n][l] for n in names]
            result[g][l] = {k: mode(z[k] for z in entries) for k in entries[0]}
    return result


def measure(path):
    goals = defaultdict(lambda: defaultdict(list))
    goal_stats = {}
    baselines = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            items = {(x["arm"], x["policy"]): x for x in row["episodes"]}
            for a in ARMS:
                for m in ("auto", "gate", "full", "cap"):
                    r = alternate(items[a, "auto"], items[a, "gate"], m)
                    goals[row["task"]][a + "." + m].append(r)
    contrasts = [
        (a + "." + x, a + "." + y)
        for a in ARMS
        for x, y in [("auto", "gate"), ("auto", "cap"), ("cap", "gate"), ("full", "gate")]
    ]
    contrasts.extend(
        (x + "." + m, y + "." + m)
        for m in ("auto", "gate", "full", "cap")
        for x, y in [
            ("plain", "table"),
            ("plain", "rule"),
            ("table", "rule"),
            ("copy", "table"),
            ("copy", "rule"),
        ]
    )
    paired = {}
    for n, g in goals.items():
        goal_stats[n] = {k: stats(v) for k, v in g.items()}
        for k, d in goal_stats[n].items():
            assert abs(d["acc"] - d["supported"] - d["unsupported_correct"]) < 1e-10
        freq = Counter(x["label"] for x in g["plain.auto"])
        baselines[n] = max(freq.values()) / sum(freq.values())
        paired[n] = {x + "_to_" + y: differences(g[x], g[y]) for x, y in contrasts}
    comp = {}
    for n in sorted(goals):
        if n.endswith("p"):
            comp[n[:-1]] = {
                a + "." + p: complements(goals[n][a + "." + p], goals[n[:-1] + "n"][a + "." + p], p)
                for a in ARMS
                for p in ("auto", "gate")
            }
    groups = defaultdict(list)
    for n, t in TASKS.items():
        for k in [
            "all",
            t.family,
            (
                "query_advantage"
                if (t.family == "route" or (t.family == "pairs" and t.k < 3))
                else "stop_control"
            ),
        ]:
            groups[k].append(n)
    scenes = {k: [n[:-1] for n in v if n.endswith("p")] for k, v in groups.items()}
    r = dict(
        metrics=rollup(goal_stats, groups, next(iter(goal_stats.values())), mean),
        majority={k: mean(baselines[n] for n in ns) for k, ns in groups.items()},
        transitions=rollup(paired, groups, next(iter(paired.values())), sum),
        complements=rollup(comp, scenes, next(iter(comp.values())), sum),
        per_goal=goal_stats,
        per_scene_pairs=comp,
        per_goal_transitions=paired,
    )
    for group, vs in r["metrics"].items():
        for k, d in vs.items():
            d["n"] = sum(goal_stats[n][k]["n"] for n in groups[group])
            d["zero_read"] = sum(goal_stats[n][k]["zero_read"] for n in groups[group])
            if k.endswith(".full"):
                for x in ("next_tool_changes", "stop_changes", "excess"):
                    d.pop(x)
    assert len(r["per_goal"]) == 36 and r["metrics"]["all"]["plain.auto"]["n"] == 3072
    return r
