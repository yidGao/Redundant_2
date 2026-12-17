import json
from validate import HOLD, check, read_csv

OPP = HOLD.parent / "reversed_question"


def pairs(r, k):
    path = k + "_pairs.csv"
    return {
        (x["n"], x["world0"], x["read"]): x
        for x in (read_csv(r, path) if (r / "statistics" / path).exists() else [])
        if int(x["k"])
    }


def strict(p):
    return {i: x for i, x in p.items() if x["C"] == "1" and x["same"] == "1" and x["V"] == "1"}


def compare():
    first = json.loads((HOLD / "panel.json").read_bytes())
    second = json.loads((OPP / "panel.json").read_bytes())
    for x, y in zip(first, second):
        assert dict(x, gold="YN"[x["gold"] == "Y"]) == y
    assert (HOLD / "policy.py").read_bytes() == (OPP / "policy.py").read_bytes()
    d = json.loads((OPP / "statistics/wiki.json").read_bytes())
    for key, y in d.items():
        a = y["audit"] = check(OPP, *key.split("_"), second, y)
        u = pairs(HOLD, key)
        v = pairs(OPP, key)
        s, t = strict(u), strict(v)
        common = set(s) & set(t)

        def req(u):
            return {(x["n"], x["request"]) for x in u.values()}

        same = [
            i for i in common if s[i]["request"] == t[i]["request"] and s[i]["s0"] == t[i]["s0"]
        ]
        y["overlap"] = dict(
            requests=len(req(u) & req(v)),
            pairs=len(set(u) & set(v)),
            strict=len(common),
            exact=len(same),
            both=sum(s[i]["B"] == t[i]["B"] == "1" for i in common),
            exact_both=sum(s[i]["B"] == t[i]["B"] == "1" for i in same),
        )
        print(
            key,
            "strict",
            a["B"],
            a["T"],
            "wrong proposal",
            a["answer_yes"]["B"],
            a["answer_yes"]["T"],
            "right proposal",
            a["answer_no"]["B"],
            a["answer_no"]["T"],
            "overlap",
            y["overlap"],
        )
    (OPP / "statistics/verified.json").write_text(
        json.dumps(d, indent=1, sort_keys=True), encoding="utf8"
    )


if __name__ == "__main__":
    compare()
