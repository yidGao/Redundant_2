"""Verify table bodies against the recomputed data. Controls are grouped by the unit of comparison."""

from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys, csv, json


def load(p):
    return json.loads(p.read_bytes())


RUN = Path(sys.argv[1])
DEST = RUN / "json_actions"
OLD = RUN / "adaptive_evidence"
DATA = RUN / "choice"
expected = load(Path(sys.argv[2]))
seen = set()


def lines(key):
    seen.add(key)
    return list(expected[key]["rows"])


def verify(name, rows):
    observed = [list(map(str, row)) for row in rows if row is not None]
    check = lines(name)
    assert len(check) == len(observed), (name, len(check), len(observed))
    for n, (x, y) in enumerate(zip(observed, check)):
        assert x == y, (name, n, x, y)


def pct(n, m):
    return f"{n * 100 / m:.2f}" if m else "--"


def ratio(n, m):
    return f"{n}/{m}" if m else "--"


def record(f):
    with (DATA / f).open(encoding="utf8", newline="") as src:
        return list(csv.DictReader(src))


def numbers():
    d = {k: json.loads((DATA / (k + "_analysis.json")).read_bytes()) for k in ("q8", "mistral")}
    read = lambda j, g, kind, k: next(
        r for r in d[j]["counts"] if (r["panel"], r["design"], r["left"]) == (g, kind, k)
    )
    changes = record("action_changes.csv")
    rows = lines("open")
    marg = lines("marginal")
    ctl = lines("open_control")
    cases = lines("open_world")
    for i, kind in enumerate(["matched", "autonomous"]):
        idx = 0
        axis = lines(kind)
        for g in ["original", "pages"]:
            for j in ["q8", "mistral"]:
                a = read(j, g, kind, "open")
                z = read(j, g, kind, 0)
                t = next(
                    v
                    for v in changes
                    if v["policy"] == j
                    and v["panel"] == g
                    and v["block"] == ["pairs", "self"][i]
                    and v["left"] == "open"
                )
                assert rows.pop(0)[3:] == list(
                    map(
                        str,
                        [
                            a["N"],
                            a["E"],
                            a["F"],
                            pct(a["E"], a["N"]),
                            t["stop"] or 0,
                            t["tool"] or 0,
                            a["X"],
                            ratio(z["F"], z["E"]),
                        ],
                    )
                )
                if i == 0:
                    e = read(j, g, "endorsed", "open")
                    f = read(j, g, "fixed", "open")
                    u = read(j, g, "autonomous", "open")
                    assert ctl.pop(0)[2:] == list(
                        map(
                            str,
                            [
                                ratio(a["H"], a["C"]),
                                e["N"],
                                e["E"],
                                e["F"],
                                pct(e["E"], e["N"]),
                                f["N"],
                                f["E"],
                                f["F"],
                                f["X"],
                                ratio(u["H"], u["C"]),
                            ],
                        )
                    )
                    vv = next(v for v in d[j]["worlds"] if v["panel"] == g)
                    assert cases.pop(0)[2:] == [
                        str(vv[col])
                        for col in [
                            "episodes",
                            "R",
                            "D",
                            "correct",
                            "supported",
                            "early",
                            "failure",
                        ]
                    ] + ["%.2f" % (vv["reads"] / vv["episodes"])]
                for k in range(5 if g == "original" else 4):
                    v = read(j, g, kind, k)
                    assert axis[idx][2:] == [str(k)] + [
                        str(v.get(col, 0)) for col in ["N", "AA", "AR", "RA", "RR", "X", "F"]
                    ] + [
                        pct(v["E"], v["N"]),
                        pct(v["F"], v["E"]),
                        pct(v["F"], v["N"]),
                        ratio(v["H"], v["C"]),
                    ]
                    assert marg[idx][3 + i * 6 : 9 + i * 6] == [
                        pct(v.get(col, 0), v["N"]) for col in ["A0", "R0", "X0", "A1", "R1", "X1"]
                    ]
                    idx += 1
        assert len(axis) == idx == len(marg)
    assert not rows and not ctl and not cases
    orders = lines("orders")
    for x in record("orders.csv"):
        e, f, n, c, l, a, b = (int(x[k]) for k in ("E", "F", "N", "C", "L", "F_other", "E_other"))
        assert orders.pop(0)[1:] == [
            x["order"],
            str(n),
            str(e),
            str(f),
            pct(e, n),
            pct(f, e),
            x["Switch"],
            x["X"],
            ratio(l, c),
            ratio(a, b),
            x["F0"] + "/" + x["E0"],
        ]
    assert not orders
    table = lines("loo")
    assert len(table) == 26
    for ix, policy in enumerate(["q32_main", "q8_main", "q8_menu", "phi_menu", "mistral_menu"], 1):
        z = [r for r in record("source_deletions.csv") if r["policy"] == policy + "_pages"]
        assert [
            "None"
            if r["exclude"] == "all"
            else "Both"
            if r["exclude"] == "both"
            else r["exclude"][4:]
            for r in z
        ] == [r[0] for r in table]
        assert [pct(int(r["F"]), int(r["E"])) for r in z] == [r[ix] for r in table]
    print("Verified choice controls and source deletions.")


numbers()
data = load(RUN / "reply_transfer/counts.json")
names = {
    "q8": "Qwen3-8B",
    "q32": "Qwen3-32B",
    "phi": "Phi-4-mini",
    "mistral": "Mistral-7B",
    "demo": "Mistral + examples",
}
group = {"original": "Original", "pages": "Pages", "quota": "Quota", "full": "Intact"}


def condition_name(m, g):
    if m == "demo":
        return "mistral_demo_" + g
    if m in ["q8", "q32"] and g == "original":
        m = {"q8": "qwen8", "q32": "qwen32"}[m]
    return m + "_main_" + g


def get(m, g):
    return data.get(condition_name(m, g), dict(total={}, by_scene={}))


def val(m, g, s=None):
    obj = get(m, g)
    return Counter(obj["total"] if s == None else obj["by_scene"].get(s, {}))


def div(a, b):
    return str(a) + "/" + str(b) if b else "--"


models = ["q32", "q8", "phi", "mistral"]
body = []
early = []
traject = []
demo = []
for g in group:
    if g != "original":
        if g != "full":
            body.append(None)
            early.append(None)
        traject.append(None)
    for i, m in enumerate(models + ["demo"]):
        x = val(m, g)
        tag = [group[g] if i == 0 else "", names[m]]
        row = [x[k] for k in ["R", "D", "E", "F"]] + [
            pct(x["E"], x["R"]),
            pct(x["F"], x["E"]),
            pct(x["F"], x["R"]),
            div(x["F_scenes"], x["scenes"]),
        ]
        if g != "full" and m != "demo":
            body.append(tag + row + [x["invalid"]])
            if m in ("q32", "q8"):
                early.append(
                    tag
                    + [
                        x["C"],
                        x["H"],
                        pct(x["H"], x["C"]),
                        x["Hsame"],
                        div(x["immediate_H"], x["immediate_C"]),
                        x["bothwrong"],
                        div(x["wrong"], 2 * x["C"]),
                    ]
                )
        if g != "full" and m == "demo":
            demo.append([group[g]] + row + [x["C"], x["H"]])
        traject.append(
            tag
            + [
                x["cases"],
                x["invalid"],
                x["acc"],
                x["late"],
                div(x["harm"], x["initial"]),
                div(x["gain"], x["initial_bad"]),
                div(x["matched_harm"], x["matched"]),
            ]
        )
verify("transfer_pairs", body)
verify("transfer_cases", traject)
verify("transfer_demo", demo)
for g in ["original", "pages", "quota"]:
    ms = models[:2] + ["q8_menu", "phi_menu", "mistral_menu"]
    ordered = sorted(set(s for m in ms for s in get(m, g)["by_scene"]))
    rows = []
    for s in ordered:
        title = (
            s.replace("backup", "Backup ").replace("route", "Route ").replace("pairs", "Pairs ")
            if g == "original"
            else s.split("_")[1]
        )
        if rows and g == "original" and s[-1] == "1":
            rows.append(None)
        row = [title]
        for m in ms:
            if m.endswith("_menu"):
                x = Counter(data.get(m + "_" + g, {}).get("by_scene", {}).get(s, {}))
            else:
                x = val(m, g, s)
            row.extend([str(x["E"]) + "/" + str(x["R"]), x["F"], pct(x["F"], x["E"])])
        rows.append(row)
    verify("by_" + g, rows)
menu = []
menu_cases = []
force = []
for g in group:
    if g != "original":
        menu_cases.append(None)
        if g != "full":
            menu.append(None)
            force.append(None)
    for i, m in enumerate(["q8", "phi", "mistral"]):
        x = Counter(data.get(m + "_menu_" + g, {}).get("total", {}))
        pre = [group[g] if not i else "", names[m]]
        if g != "full":
            menu.append(
                pre
                + [
                    x["R"],
                    x["D"],
                    x["E"],
                    x["F"],
                    pct(x["F"], x["E"]),
                    div(x["F_scenes"], x["scenes"]),
                    div(x["H"], x["C"]),
                    div(x["open_F"], x["open_E"]),
                    x["invalid"],
                ]
            )
        menu_cases.append(
            pre
            + [
                x["cases"],
                x["invalid"],
                x["acc"],
                x["late"],
                div(x["harm"], x["initial"]),
                div(x["gain"], x["initial_bad"]),
                div(x["immediate_H"], x["immediate_C"]),
                div(x["Hsame"], x["H"]),
            ]
        )
    if g != "full":
        for i, m in enumerate(models + ["demo"]):
            if g == "original" and i < 2:
                continue
            x = val(m, g)
            force.append(
                [
                    group[g] if i == (2 if g == "original" else 0) else "",
                    names[m],
                    x["D"],
                    x["probe_E"],
                    x["probe_F"],
                    div(x["probe_F_scenes"], x["scenes"]),
                    div(x["probe_H"], x["probe_C"]),
                ]
            )
verify("transfer_menu", menu)
verify("menu_outcomes", menu_cases)
verify("transfer_probes", force)


def pct(x, d=100):
    return str((Decimal(str(x)) * d).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def number(x):
    return pct(x, 1)


def row(*v):
    return v


def pair(a, b):
    return f"{a}/{b}"


arms = [("plain", "Goal"), ("copy", "Copy"), ("table", "Table"), ("rule", "Rule")]
models = [("qwen8", "8B"), ("qwen32", "32B")]


def main_table():
    rows = []
    for m, title in models:
        for name, suffix in [("Letters", ""), ("Prefix", "_action")]:
            d = load(OLD / (m + suffix) / "summary.json")
            t = d["arms"]["table.auto"]
            r = d["arms"]["rule.auto"]
            g = d["arms"]["table.gate"]
            p = d["pairs"]["table.auto_to_table.gate"]
            rows.append(
                row(
                    title if not suffix else "",
                    name,
                    pct(t["correct"]),
                    pct(t["success"]),
                    number(t["reads"]),
                    pct(r["correct"]),
                    pct(r["success"]),
                    number(r["reads"]),
                    pct(g["correct"]),
                    number(g["reads"]),
                    pair(p["correct_gain"], p["correct_loss"]),
                )
            )
        for panel, name in [("original", "JSON"), ("extension", "JSON, new")]:
            d = load(DEST / m / "summary.json")["strict"][panel]
            t = d["metrics"]["table.auto"]
            r = d["metrics"]["rule.auto"]
            g = d["metrics"]["table.gate"]
            p = d["pairs"]["table"]
            rows.append(
                row(
                    "",
                    name,
                    pct(t["acc"]),
                    pct(t["supp"]),
                    number(t["reads"]),
                    pct(r["acc"]),
                    pct(r["supp"]),
                    number(r["reads"]),
                    pct(g["acc"]),
                    number(g["reads"]),
                    pair(p["acc_gain"], p["acc_loss"]),
                )
            )
    verify("transfer", rows)


def appendix():
    detail = []
    pairs = []
    late = []
    family = []
    for panel, tag in [("original", "Original"), ("extension", "New")]:
        for m, title in models:
            d = load(DEST / m / "summary.json")["strict"][panel]
            for a, l in arms:
                t = d["metrics"][a + ".auto"]
                g = d["metrics"][a + ".gate"]
                detail.append(
                    row(
                        tag if a == "plain" else "",
                        title if a == "plain" else "",
                        l,
                        pct(t["acc"]),
                        pct(t["ba"]),
                        pct(t["supp"]),
                        pct(t["invalid"]),
                        number(t["reads"]),
                        pct(g["acc"]),
                        pct(g["ba"]),
                        pct(g["invalid"]),
                        number(g["reads"]),
                        number(g["calls"]),
                    )
                )
            b = d["pairs"]["rule-table"]
            e = d["pairs"]["table"]
            s = d["late"]
            pairs.append(
                row(
                    tag if m == "qwen8" else "",
                    title,
                    pair(b["acc_gain"], b["acc_loss"]),
                    pair(b["supp_gain"], b["supp_loss"]),
                    b["loss_to_guess"],
                    b["loss_to_invalid"],
                    pair(e["acc_gain"], e["acc_loss"]),
                    s["early_n"],
                    s["late_n"],
                    s["matched"],
                )
            )
            q = d["diff"]
            late.append(
                row(
                    tag if m == "qwen8" else "",
                    title,
                    pair(s["history_gain"], s["history_loss"]),
                    pair(s["wording_gain"], s["wording_loss"]),
                    pct(q["gate_history"]),
                    pct(q["gate_prompt"]),
                    pct(q["gate_early"]),
                    pct(q["gate_invalid"] + q["gate_forcefail"]),
                    pct(q["gate_acc"]),
                )
            )
        labels = {
            "backup": "Fallback",
            "pairs": "Pairs",
            "route": "Selector",
            "sequence": "Stages",
            "disagree": "Conflicts",
            "overlap": "Votes",
            "best": "Choice",
        }
        for i, k in enumerate(d["families"]):
            vs = []
            for m, _ in models:
                z = load(DEST / m / "summary.json")["strict"][panel]["families"][k]["diff"]
                vs.extend(
                    [
                        pct(z["rule_acc"]),
                        pct(z["rule_supp"]),
                        pct(z["gate_acc"]),
                        number(z["gate_reads"]),
                    ]
                )
            family.append(row(tag if not i else "", labels[k], *vs))
    for name, r in zip(("full", "paired", "shift", "family"), (detail, pairs, late, family)):
        verify("json_" + name, r)


def last():
    data = load(DEST / "last_read.json")
    rows = []
    for m, size in models + [("mistral", "M7")]:
        for setting, label in [
            ("", "Letters"),
            ("_action", "Prefix"),
            ("_original", "JSON"),
            ("_new", "JSON, new"),
        ]:
            k = m + setting
            if k not in data:
                continue
            v = []
            for arm in ("table", "rule"):
                x = data[k][arm]["all"]
                v += [
                    x["read"],
                    x["eligible"],
                    x["flip"],
                    pair(x["flip_scenes"], x["eligible_scenes"]) if x["eligible_scenes"] else "--",
                ]
                v += [x["same_flip"] if setting in ("_new", "_original") else "--"]
            rows.append(row(size if not setting else "", label, *v))
    verify("json_branches", rows)


main_table()
appendix()
last()
assert set(expected) == seen and len(seen) == 23
print("Verified 23 control tables, including percentages, invalid actions and zero-coverage cells.")
