"""Descriptive split of observable next-action changes. No extrapolation to missing answers."""

from sources import BASE
from sources import csvout
from collections import Counter
import csv


def compare(rows):
    tot = Counter(N=len(rows))

    def changed(x):
        if "X" in x["outcome"]:
            return "fails"
        if x["act0"] == x["act1"]:
            return "same"
        return {"AA": "label", "RR": "tool", "AR": "stop", "RA": "stop"}[x["outcome"]]

    for x in rows:
        c = changed(x)
        tot[c] += 1
        if c == "stop":
            a = x["act0"] if x["outcome"] == "AR" else x["act1"]
            tot["stop_ok"] += int(a == x["gold"])
        if c in ["stop", "tool", "label"]:
            tot["any_change"] += 1
        tot["immediate"] += (
            x["first_step"] == "True" and x["flip"] == "True" and x["probe_ok"] == "True"
        )
    for c in ("tool", "label", "stop"):
        tot[c + "_scenes"] = len({x["scene"] for x in rows if changed(x) == c})
    assert sum(tot[k] for k in ("fails", "same", "label", "tool", "stop")) == len(rows)
    assert tot["label"] == sum(x["flip"] == "True" for x in rows)
    return tot


def run():
    out = []
    for f in ("pairs", "self", "fixed"):
        data = {}
        for j in ["q8", "mistral"]:
            path = BASE / (j + "_" + f + ".csv")
            if not path.exists():
                continue
            d = list(csv.DictReader(path.open()))
            data[j] = d
            for panel in ["original", "pages"]:
                arr = [r for r in d if r["panel"] == panel]
                for k in ["open", "endorsed", "variable", "0", "1", "2", "3", "4"]:
                    a = [
                        r
                        for r in arr
                        if (
                            k == r["k"]
                            or (
                                r["k"] != "0"
                                and (
                                    k == "open"
                                    or k == "endorsed"
                                    and r["endorse"] == "True"
                                    or k == "variable"
                                    and int(r["variable"]) > 0
                                )
                            )
                        )
                    ]
                    res = compare(a)
                    out.append(dict(policy=j, block=f, panel=panel, left=k, **res))
                    if k == "open" and f != "fixed":
                        print(
                            f,
                            j,
                            panel,
                            " ".join(
                                str(res[k])
                                for k in (
                                    "N",
                                    "same",
                                    "fails",
                                    "stop",
                                    "stop_ok",
                                    "tool",
                                    "label",
                                    "any_change",
                                    "stop_scenes",
                                    "tool_scenes",
                                    "immediate",
                                )
                            ),
                        )
        if f == "pairs":
            for panel in ["original", "pages"]:
                v = [
                    [x for x in data[j] if x["panel"] == panel and int(x["k"]) > 0]
                    for j in ("q8", "mistral")
                ]
                assert len(v[0]) == len(v[1])
                co = Counter()
                for x, y in zip(*v):
                    assert all(
                        x[k] == y[k]
                        for k in ["panel", "goal", "prefix", "read", "gold", "origin", "k"]
                    )
                    co["bothanswer"] += x["outcome"] == y["outcome"] == "AA"
                    co["bothchoose"] += x["endorse"] == y["endorse"] == "True"
                    co["chooseanswer"] += (
                        x["endorse"] == y["endorse"] == "True"
                        and x["outcome"] == y["outcome"] == "AA"
                    )
                print(panel, co)
    csvout(BASE / "action_changes.csv", out)


if __name__ == "__main__":
    run()
