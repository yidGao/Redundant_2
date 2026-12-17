"""Typeset the coupled-pair comparisons from replayed counts."""

from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "table_output"
OUT.mkdir(parents=True, exist_ok=True)


def get(p, n="verified"):
    return json.loads((p / "statistics" / (n + ".json")).read_bytes())


def ratio(f, n):
    return str(f) + "/" + str(n) if n else "--"


def pct(f, n):
    return ("%.2f" % (100 * f / n)) if n else "--"


def line(*a):
    return " & ".join(map(str, a)) + r" \\"


def table(k, fmt, h, rows, cap):
    s = "\n".join(
        [
            r"\begin{table*}[!t]",
            r"\centering",
            r"\tablebodyfont",
            r"\setlength{\tabcolsep}{1.4pt}",
            r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + fmt + "@{}}",
            r"\toprule",
            h,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular*}",
            r"\caption{" + cap + "}",
            r"\label{tab:" + k + "}",
            r"\end{table*}",
        ]
    )
    (OUT / ("table_" + k + ".tex")).write_bytes((s + "\n").encode())


def linesplit(*a):
    for z in a:
        if z:
            z.append(r"\midrule")


sizes = [("Initial", ROOT), ("Held out", P / "heldout")]
arms = {
    "q8_json": ("8B", "JSON"),
    "q8_balanced": ("8B", "Choice"),
    "mistral_json": ("M7", "JSON"),
    "mistral_balanced": ("M7", "Choice"),
}
legacy = {
    "q32_main": "32B, free",
    "q8_main": "8B, free",
    "q8_menu": "8B, list",
    "mistral_menu": "M7, list",
    "q8_balanced": "8B, choice",
    "mistral_balanced": "M7, choice",
}


def run():
    old = get(ROOT, "previous")
    rows = []
    for task in ["original", "pages"]:
        linesplit(rows)
        for i, (k, title) in enumerate(legacy.items()):
            o = old[k + "_" + task]["open"]
            rows.append(
                line(
                    task.title() if not i else "",
                    title,
                    o["N"],
                    ratio(o["F"], o["E"]),
                    o["V"],
                    o["B"],
                    pct(o["B"], o["V"]),
                    ratio(o["same_B"], o["same"]),
                    o["same_correctProbe"],
                    o["same_B_sources"],
                )
            )
    table(
        "later",
        "llrrrrrrrr",
        line("Task", "Policy", "$N$", "Immediate", "$V$", "$B$", "$B/V$", "$J/M$", "Prior", "Src."),
        rows,
        r"Retrospective test with at least one tool left after the changed reply. $N$ counts world pairs. Immediate gives flips out of pairs with two immediate answers. $V$ have two valid final answers and $B$ of them flip ($B/V$ in percent). $J/M$ requires identical further reads. Prior counts those $J$ with a correct first probe. Src.\ counts scenarios or tables with at least one such path-matched flip, regardless of probe. Free and list generate JSON. Choice scores rotated menus. 8B and 32B denote Qwen3, M7 denotes Mistral-7B. Dashes indicate empty denominators.",
    )
    rows = []
    accuracy = []
    stability = []
    perkey = []
    episodes = []
    split = []
    for name, root in sizes:
        y = get(root)
        linesplit(rows, accuracy, stability, perkey, episodes, split)
        for i, (k, (model, dec)) in enumerate(arms.items()):
            v = y[k]
            o = v["open"]
            a = v["audit"]
            tag = name if not i else ""

            def t(key):
                return o.get(key, 0)

            def r(x, y):
                return ratio(t(x), t(y))

            rows.append(
                line(
                    tag,
                    model,
                    dec,
                    t("req"),
                    t("N"),
                    r("F", "E"),
                    t("V"),
                    t("B"),
                    r("both_B", "both"),
                    r("same_B", "same"),
                    ratio(a["hit_src"], a["src"]),
                )
            )
            accuracy.append(
                line(
                    tag,
                    model,
                    dec,
                    t("P"),
                    pct(t("prior"), t("P")),
                    pct(t("finalOK"), 2 * t("P")),
                    t("loss"),
                    t("gain"),
                    t("pair0only"),
                    t("pair1only"),
                    t("B"),
                )
            )
            stability.append(
                line(
                    tag,
                    model,
                    dec,
                    ratio(a["B"], a["T"]),
                    ratio(a["ub"], a["ut"]),
                    ratio(a["early_hit"], a["correct"]),
                    a["nonlast"],
                    pct(a.get("mean", 0), int(bool(a["T"]))),
                    pct(a.get("lo", 0), int(bool(a["T"]))),
                    pct(a.get("hi", 0), int(bool(a["T"]))),
                )
            )
            episodes.append(
                line(
                    tag,
                    model,
                    dec,
                    v["episodes"],
                    v["correct"],
                    v["supported"],
                    v["early"],
                    v["episodes"] - v["valid"],
                    v["late"],
                    "%.2f" % (v["reads"] / v["episodes"]),
                )
            )
            perkey.append(
                line(
                    tag,
                    model,
                    dec,
                    *[
                        ratio(v["group_" + str(h)].get(a0, 0), v["group_" + str(h)].get(b, 0))
                        for h in [1, 2]
                        for a0, b in [("B", "V"), ("same_B", "same")]
                    ],
                    *[
                        ratio(a[sub]["B"], a[sub]["T"])
                        for sub in ("answer_yes", "answer_no", "neither")
                    ],
                )
            )
            z = v["closed"]
            split.append(
                line(
                    tag,
                    model,
                    dec,
                    r("V", "N"),
                    pct(t("B"), t("N")),
                    r("mixed_B", "mixed"),
                    r("diff_B", "diff"),
                    r("notLast_B", "notLast"),
                    r("firstsame_B", "firstsame"),
                    ratio(z.get("B", 0), z.get("V", 0)),
                )
            )
    table(
        "lookups",
        "lllrrrrrrrr",
        line(
            "Panel",
            "LM",
            "Policy",
            "Req.",
            "$N$",
            "Immediate",
            "$V$",
            "$B$",
            "Both read",
            "$J/M$",
            "Tables",
        ),
        rows,
        r"Independent lookup tasks. Each row starts from empty histories. Req.\ counts distinct eligible read requests before fixing unread records. $N$ counts resulting world pairs with at least one tool left. Immediate and Both read report flips out of valid comparisons at the next decision and after both agents read further, respectively. $J/M$ requires exactly the same later reads. Tables counts sources with a strict flip out of those with a strict comparison. JSON lists actions and permits free generation. Choice balances positions. A dash means no comparison.",
    )
    table(
        "delivery_acc",
        "lllrrrrrrrr",
        line(
            "Panel",
            "LM",
            "Policy",
            "$P$",
            "Probe",
            "Final",
            "Lost",
            "Gained",
            "Only 0",
            "Only 1",
            "$B$",
        ),
        accuracy,
        r"Earlier probe versus final correctness, with tools available after the intervention. $P$ of the $V$ valid pairs also have a valid first probe. Probe and Final give accuracy in percent over the same $2P$ endpoints, counting the shared probe twice. Lost and Gained count changes over these endpoints. The last three columns use all $V$ pairs. Only 0 and Only 1 count pairs in which just that branch is correct. They sum to $B$. The numbering of the two records is arbitrary.",
    )
    table(
        "robust",
        "lllrrrrrrr",
        line("Panel", "LM", "Policy", "$J/M$", "Unique", "Earlier", "Open", "Mean", "Min", "Max"),
        stability,
        r"Sensitivity of the strict test. Unique collapses pairs with identical visible histories, including the entire continuation. Earlier restricts $J/M$ to correct first probes. Open counts strict flips ending with at least one unused tool on both branches. Mean weights each table with $M>0$ equally. Min and Max give the extrema of the pooled percentage after dropping each table in turn. This is a sensitivity range, without a confidence interpretation.",
    )
    table(
        "caselook",
        "lllrrrrrrr",
        line(
            "Panel",
            "LM",
            "Policy",
            "Cases",
            "Correct",
            "Supported",
            "Early",
            "Failed",
            "Late",
            "Reads",
        ),
        episodes,
        r"Unconditional lookup performance. Each case is a question and a complete assignment of rows. Supported counts correct answers with a matching row observed. Early counts answers before that row. Failed includes malformed actions, repeat reads and exact ties. Late counts cases with a read after the match, including failures. Reads is the mean per case.",
    )
    table(
        "keylook",
        "lllrrrrrrr",
        line(
            "Panel",
            "LM",
            "Policy",
            "$B/V$ (1)",
            "$J/M$ (1)",
            "$B/V$ (2)",
            "$J/M$ (2)",
            "True",
            "False",
            "Absent",
        ),
        perkey,
        r"One and two key conditions are denoted by (1) and (2). True and False split $J/M$ by proposal correctness. Absent restricts $J/M$ to cases in which neither alternative returns the proposed value in the answer column. It does not restrict earlier or later rows.",
    )
    table(
        "splitlook",
        "lllrrrrrrr",
        line(
            "Panel", "LM", "Policy", "$V/N$", "$B/N$", "Mixed", "Diverge", "Open", "First", "Last"
        ),
        split,
        r"Coverage and subsequent actions. $B/N$ is the percentage of all opportunities with witnessed final differences. Mixed means only one branch reads again. Diverge requires two nonempty but different continuations. Open restricts $B/V$ to pairs that end with tools on both branches. First restricts $J/M$ to requests made immediately at sufficiency. Last reports flips out of valid terminal comparisons when the intervention itself consumes the last tool.",
    )


if __name__ == "__main__":
    run()
