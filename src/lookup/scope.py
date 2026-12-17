"""Calculate source coverage, shared opportunities and unexhausted disagreements."""

import json
from compare import OPP, pairs, strict
from validate import ROOT, HOLD, counts


def cover(r):
    d = {}
    sources = lambda x: {t["source"] for t in x.values()}
    a = {
        k: strict(pairs(r, k))
        for k in ("q8_json", "q8_balanced", "mistral_json", "mistral_balanced")
    }
    for k, v in a.items():
        opened = [w for w in v.values() if w["open_end"] == "1"]
        d[k] = counts(opened)
        d[k]["requests_with_flip"] = len(
            set((x["n"], x["request"]) for x in opened if x["B"] == "1")
        )
        d[k]["examples"] = [
            (w["n"], w["request"], w["world0"], w["s0"], w["r0"], w["r1"], w["probe"], w["truth"])
            for w in opened
            if w["B"] == "1"
        ]
    x, y = a["q8_json"], a["mistral_json"]
    d["shared_listed_json"] = {
        "tables": len(sources(x) & sources(y)),
        "edges": len(set(x) & set(y)),
    }
    return d


if __name__ == "__main__":
    data = {r.name: cover(r) for r in [ROOT, HOLD, OPP]}
    a = data[HOLD.name]
    assert a["shared_listed_json"] == {"tables": 3, "edges": 6}

    def confirm(y, key, values):
        q = y[key]
        assert tuple(q[k] for k in ["B", "T", "hit_src", "ub", "early_hit"]) == values

    confirm(a, "q8_json", (16, 122, 4, 6, 2))
    confirm(a, "mistral_balanced", (0, 80, 0, 0, 0))
    confirm(data[OPP.name], "mistral_balanced", (4, 164, 1, 2, 4))
    confirm(data[OPP.name], "q8_json", (2, 116, 1, 1, 0))
    (ROOT / "statistics/scope.json").write_text(
        json.dumps(data, indent=1, sort_keys=True), encoding="utf8"
    )
    print("Verified common sources, matching interventions and termination with available tools.")
