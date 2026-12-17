"""Reconstruct every episode from first-token score records, with paired, macro and absolute metrics."""

from collections import defaultdict
import gzip

import json
from statistics import mean
from tasks import TASKS, ARMS, legal, decode_key
from engine import collect, episodes


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


class Replay:
    def __init__(self, path):
        import math

        self.data = {}
        self.seen = set()
        self.lens = defaultdict(list)
        self.direct = defaultdict(list)
        for x in rows(path):
            key = x["key"]
            t, a, h = decode_key(key)
            scores = x["scores"]
            assert a in ARMS and key not in self.data
            assert len(h) == len(set(c for c, _ in h))
            assert all(c in t.tools and v in (0, 1) for c, v in h)
            assert set(scores) == set(legal(t, h)) and all(
                math.isfinite(s) for s in scores.values()
            )
            assert 0 < x["tokens"] <= 512
            self.data[key] = scores
            if not h:
                self.lens[a].append(x["tokens"])
            self.direct[a].append(x["top_legal"])

    def get(self, key):
        return self.data[key]

    def ensure(self, keys):
        for k in keys:
            assert k in self.data, k
            self.seen.add(k)


METRICS = (
    "correct",
    "success",
    "early_success",
    "early_stop",
    "premature_wrong",
    "supported_wrong",
    "multi",
    "adaptive",
    "read_adaptive",
    "stop_adaptive",
    "reads",
    "extra_reads",
    "irrelevant",
    "suboptimal",
    "regret",
    "remaining",
    "all_read",
    "full_ok",
    "on_plain_ok",
    "optimal",
)


def one(group):
    out = {k: mean(int(x[k]) if isinstance(x[k], bool) else x[k] for x in group) for k in METRICS}
    for field in ("success", "correct", "full_ok"):
        out[field + "_BA"] = mean(
            mean(int(x[field]) for x in group if x["label"] == y) for y in "NY"
        )
        out[field + "_complete"] = int(all(x[field] for x in group))
    assert abs(out["reads"] - out["optimal"] - out["regret"] + out["remaining"]) < 1.0e-8
    assert abs(out["success"] + out["supported_wrong"] + out["early_stop"] - 1) < 1.0e-8
    return out


def contrast(x, y):
    assert (x["task"], x["world"], x["label"]) == (y["task"], y["world"], y["label"])
    result = {}
    for key in ("success", "correct", "full_ok"):
        result[key + "_gain"] = int(y[key] and not x[key])
        result[key + "_loss"] = int(x[key] and not y[key])
    xa = x["history"][::2] + x["answer"]
    ya = y["history"][::2] + y["answer"]
    k = next((i for i, (a, b) in enumerate(zip(xa, ya)) if a != b), None)
    kind = "same"
    if k is not None:
        kind = (
            ("answer" if xa[k] in "YN" else "read") + "_" + ("answer" if ya[k] in "YN" else "read")
        )
    for s in ("read_read", "answer_answer", "read_answer", "answer_read", "same"):
        result["first_" + s] = int(kind == s)
    loss = result["success_loss"]
    assert not loss or kind != "same"
    result.update(
        delta_reads=y["reads"] - x["reads"],
        loss_insufficient=int(loss and y["early_stop"]),
        loss_supported_wrong=int(loss and y["supported_wrong"]),
        loss_both_full_ok=int(loss and x["full_ok"] and y["full_ok"]),
        lost_after_read_change=int(loss and kind == "read_read"),
        same_answer_different_support=int(loss and y["correct"]),
        gain_lower_cost=int(result["success_gain"] and y["reads"] < x["reads"]),
    )
    detail = dict(first_difference=k, kind=kind)
    if x["arm"] == "plain" and x["policy"] == "auto":
        eligible = bool(x["multi"] and x["early_success"] and x["full_ok"] and y["full_ok"])
        strict = eligible and y["premature_wrong"] and y["on_plain_ok"]
        result.update(
            eligible=int(eligible),
            strict=int(strict),
            strict_adaptive=int(strict and x["adaptive"]),
            strict_both_multi=int(strict and y["multi"]),
            strict_after_read_change=int(strict and kind == "read_read"),
            strict_after_observation=int(strict and k is not None and k > 0),
            strict_adaptive_both_multi=int(
                strict and y["multi"] and x["adaptive"] and k is not None and k > 0
            ),
            evidence_loss_recoverable=int(loss and y["early_stop"] and y["on_plain_ok"]),
            evidence_loss_unrecovered=int(loss and y["early_stop"] and not y["on_plain_ok"]),
            both_full_ok=int(x["full_ok"] and y["full_ok"]),
            on_plain_wrong=int(x["success"] and not y["on_plain_ok"]),
        )
    return result, detail


PAIRS = (
    [(("plain", "auto"), (a, "auto")) for a in ARMS[1:]]
    + [(("table", "auto"), ("rule", "auto")), (("copy", "auto"), ("table", "auto"))]
    + [((a, "auto"), (a, "gate")) for a in ARMS]
)


def pair_name(x, y):
    return ".".join(x) + "_to_" + ".".join(y)


def aggregate(tasks):
    summary = {}
    for section in ("arms", "pairs"):
        summary[section] = {}
        for label in tasks[0][section]:
            groups = [t[section][label] for t in tasks]
            keys = groups[0].keys()
            if section == "arms":
                report = {
                    k: (
                        sum(g[k] for g in groups)
                        if k.endswith("_complete")
                        else mean(g[k] for g in groups)
                    )
                    for k in keys
                }
            else:
                report = {k: sum(g[k] for g in groups) for k in keys}
                for s in ("success", "correct", "full_ok"):
                    report[s + "_delta_pp"] = 100 * mean(
                        (g[s + "_gain"] - g[s + "_loss"]) / t["n"] for g, t in zip(groups, tasks)
                    )
                report["mean_read_delta"] = mean(
                    g["delta_reads"] / t["n"] for g, t in zip(groups, tasks)
                )
                report["goals_retained"] = sum(g["goals_retained"] for g in groups)
            summary[section][label] = report
    summary["goals"] = len(tasks)
    summary["world_pairs"] = sum(t["n"] for t in tasks)
    return summary


def analyze(book, names=None, output=None):
    from check import fixed_order

    names = names or list(TASKS)
    collect(names, book)
    if isinstance(book, Replay):
        assert book.seen == set(book.data)
    by_goal = {}
    out = None
    if output:
        out = gzip.open(output / "episodes.jsonl.gz.writing", "wt", encoding="utf-8")
    try:
        for name in names:
            t = TASKS[name]
            by_condition = defaultdict(list)
            diff = defaultdict(list)
            fixed_cost, fixed_letters = fixed_order(t)
            for w in t.worlds:
                items = episodes(t, w, book)
                for key, rec in items.items():
                    by_condition[".".join(key)].append(rec)
                comp = {}
                for x, y in PAIRS:
                    z, detail = contrast(items[x], items[y])
                    label = pair_name(x, y)
                    if x == ("plain", "auto") and y == ("table", "auto"):
                        rule = items["rule", "auto"]
                        z["loss_rescued_by_rule"] = int(z["success_loss"] and rule["success"])
                        z["strict_rescued_by_rule"] = int(z["strict"] and rule["success"])
                        z["loss_rescued_by_table_gate"] = int(
                            z["success_loss"] and items["table", "gate"]["success"]
                        )
                        z["loss_preserved_by_copy"] = int(
                            z["success_loss"] and items["copy", "auto"]["success"]
                        )
                    diff[label].append(z)
                    comp[label] = dict(**z, **detail)
                if out:
                    out.write(
                        canonical(
                            dict(task=name, world=w, episodes=list(items.values()), paired=comp)
                        )
                        + "\n"
                    )
            arm = {k: one(g) for k, g in by_condition.items()}
            for stats in arm.values():
                stats.update(
                    best_fixed_cost=fixed_cost, adaptive_saving=fixed_cost - stats["optimal"]
                )
            pair = {
                k: {metric: sum(r[metric] for r in g) for metric in g[0]} for k, g in diff.items()
            }
            for x, y in PAIRS:
                z = pair[pair_name(x, y)]
                orig = arm[".".join(x)]["success_complete"]
                dest = arm[".".join(y)]["success_complete"]
                z.update(
                    goals_retained=int(orig and dest),
                    goals_lost=int(orig and not dest),
                    goals_gained=int(dest and not orig),
                    goals_with_strict=int(z.get("strict", 0) > 0),
                )
                assert z["loss_insufficient"] + z["loss_supported_wrong"] == z["success_loss"]
                assert (
                    abs(
                        (arm[".".join(y)]["success"] - arm[".".join(x)]["success"]) * len(t.worlds)
                        - z["success_gain"]
                        + z["success_loss"]
                    )
                    < 1.0e-8
                )
            by_goal[name] = dict(
                n=len(t.worlds),
                scene=name[:-1],
                family=t.family,
                arms=arm,
                pairs=pair,
                best_fixed_order=fixed_letters,
                task_type="query_advantage"
                if fixed_cost > arm["plain.auto"]["optimal"]
                else "stop_control",
            )
    finally:
        if out:
            out.close()
    all_rows = list(by_goal.values())
    result = aggregate(all_rows)
    for dim in ("family", "scene", "task_type"):
        result[dim] = {
            group: aggregate([r for r in all_rows if r[dim] == group])
            for group in sorted({r[dim] for r in all_rows})
        }
    assert result["world_pairs"] == sum(len(TASKS[n].worlds) for n in names)
    result["headline"] = dict(
        pairs=result["world_pairs"],
        auto={
            a: {
                k: round(result["arms"][a + ".auto"][k], 5)
                for k in ("correct", "success", "reads", "early_stop", "adaptive", "all_read")
            }
            for a in ARMS
        },
        contrasts={
            a: {
                k: result["pairs"]["plain.auto_to_" + a + ".auto"][k]
                for k in (
                    "success_gain",
                    "success_loss",
                    "eligible",
                    "strict",
                    "strict_adaptive_both_multi",
                )
            }
            for a in ARMS[1:]
        },
    )
    if isinstance(book, Replay):
        result["physical_prompts"] = len(book.data)
        result["root_lengths"] = {a: mean(book.lens[a]) for a in ARMS}
        result["legal_top_fraction_unique_states"] = {
            a: mean(map(int, book.direct[a])) for a in ARMS
        }
    if output:
        (output / "episodes.jsonl.gz.writing").replace(output / "episodes.jsonl.gz")
        write(output / "by_goal.json", by_goal)
        write(output / "summary.json", result)
    return result
