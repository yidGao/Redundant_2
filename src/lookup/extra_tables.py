from tables import arms, get, legacy, line, linesplit, ratio, table
from compare import pairs, strict, OPP
from validate import counts, read_csv, HOLD, ROOT


def runextra():
    r = []
    z = []
    for key, (m, mode) in arms.items():
        base = get(HOLD)[key]
        val = get(OPP)[key]
        v = val["overlap"]
        o = val["open"]
        a = val["audit"]

        def rr(q):
            return ratio(q["B"], q["T"])

        r.append(
            line(
                m,
                mode,
                rr(base["audit"]),
                rr(a),
                rr(a["answer_yes"]),
                rr(a["answer_no"]),
                v["strict"],
                v["exact"],
                v["both"],
            )
        )

        def r2(x, y):
            return ratio(o.get(x, 0), o.get(y, 0))

        z.append(
            line(
                m,
                mode,
                val["correct"],
                val["episodes"] - val["valid"],
                val["early"],
                o.get("N", 0),
                r2("F", "E"),
                r2("B", "V"),
                r2("both_B", "both"),
                o.get("loss", 0),
                o.get("gain", 0),
            )
        )
    table(
        "polarity",
        "llrrrrrrr",
        line("LM", "Policy", "Correct?", "Wrong?", "False", "True", "Shared", "Exact", "Repeat"),
        r,
        r"Exploratory reversal on the same 320 tables. Correct? and Wrong? give $J/M$ under the two verification questions. False and True split the second ratio by whether the proposed answer matches the key (False means a mismatch). Shared counts identical world pairs and intervened tools qualifying in both runs. Exact also matches the observed tool paths between runs. Repeat counts shared pairs that flip under both questions. Dashes indicate no opportunity.",
    )
    table(
        "reverse",
        "llrrrrrrrrr",
        line(
            "LM",
            "Policy",
            "Correct",
            "Fail",
            "Early",
            "$N$",
            "Immediate",
            "$B/V$",
            "Both read",
            "Lost",
            "Gained",
        ),
        z,
        r"All cases under the reversed question. Correct, failures and early answers count complete cases out of 5,120 per policy. The remaining columns give paired outcomes as in Tables~\ref{tab:lookups} and~\ref{tab:delivery_acc}. The reversal changes which requests are reached, even though the records stay fixed.",
    )
    u = []
    for name, root in [("Initial", ROOT), ("Held out", HOLD), ("Reversed", OPP)]:
        linesplit(u)
        for i, (key, (m, mode)) in enumerate(arms.items()):
            a = get(root)[key]["audit"]
            y = list(strict(pairs(root, key)).values())
            early = [x for x in y if x["open_end"] == "1"]
            yes = [x for x in early if x["probe"] == x["truth"]]

            def tally(q):
                return ratio(sum(x["B"] == "1" for x in q), len(q))

            assert sum(int(x["B"]) for x in early) == a["nonlast"]
            u.append(
                line(
                    name if not i else "",
                    m,
                    mode,
                    tally(early),
                    tally(yes),
                    tally([x for x in y if x["open_end"] == "0"]),
                    ratio(a["early_hit"], a["correct"]),
                    ratio(a["hit_src"], a["src"]),
                    ratio(a["ub"], a["ut"]),
                )
            )
    table(
        "closure",
        "lllrrrrrr",
        line(
            "Panel", "LM", "Policy", "Open", "Open, prior", "Exhausted", "Prior", "Tables", "Unique"
        ),
        u,
        r"When do the matched paths stop? Open restricts $J/M$ to paths ending with another tool available, Exhausted to paths using all five tools. Prior requires an earlier correct probe. Tables gives sources with strict flips out of sources with strict comparisons. Unique counts each visible pair once, irrespective of unobserved rows. Reversed uses the held-out records again.",
    )
    old = get(ROOT, "previous")
    o = []
    for panel in ["original", "pages", "quota"]:
        linesplit(o)
        first = True
        for arm, desc in list(legacy.items()) + [
            ("mistral_main", "M7, free"),
            ("phi_main", "Phi, free"),
            ("phi_menu", "Phi, list"),
        ]:
            k = arm + "_" + panel
            if k not in old:
                continue
            b = old[k]
            x = b["open"]

            def r3(key):
                return x.get(key, 0)

            y = [
                r
                for r in read_csv(ROOT, k + "_pairs.csv")
                if r["k"] != "0" and r["s0"] and r["s0"] == r["s1"] and r["V"] == "1"
            ]
            a = counts(y)
            assert a["B"] == r3("same_B") and a["T"] == r3("same")
            o.append(
                line(
                    panel.title() if first else "",
                    desc,
                    r3("N"),
                    ratio(r3("V"), r3("N")),
                    ratio(r3("B"), r3("V")),
                    ratio(a["B"], a["T"]),
                    ratio(a["early_hit"], a["correct"]),
                    ratio(a["ub"], a["ut"]),
                    a["nonlast"],
                    a["hit_src"],
                )
            )
            first = False
    table(
        "history",
        "llrrrrrrrr",
        line("Task", "Policy", "$N$", "$V/N$", "$B/V$", "$J/M$", "Prior", "Unique", "Open", "Src."),
        o,
        r"Retrospective final-answer analysis on the three earlier panels. Fractions are raw counts. Prior restricts $J/M$ to correct first probes. Unique collapses unobserved completions. Open counts strict flips that end with a tool still available. Src.\ counts sources with a strict flip. Failed generations can give zero coverage. Quota was not run with structured choice.",
    )


if __name__ == "__main__":
    runextra()
