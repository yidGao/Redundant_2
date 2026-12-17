"""Rebuild Table 1 from the immediate request records verified by replay.py."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys


def aggregate(path):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf8") as f:
        for r in map(json.loads, f):
            if r["E"] and r["short"] == r["truth"]:
                groups[r["condition"]].append(r)
    for panel in ["original", "pages", "quota"]:
        yield r"\midrule"
        for size in ("32", "8"):
            prefix = "qwen" if panel == "original" else "q"
            items = groups[prefix + size + "_main_" + panel]
            next_items = [t for t in items if t["history"] == t["first"]]

            def flip(item):
                return set(item["ends"]) == {"Y", "N"}

            c = len(items)
            lost = sum(map(flip, items))
            repeat = sum(flip(t) and t["fixed"] == t["ends"] for t in items)
            both = sum(t["truth"] not in t["ends"] for t in items)
            errors = sum(a != t["truth"] for t in items for a in t["ends"])
            assert errors == lost + 2 * both
            if panel == "original" and size == "32":
                assert sum(flip(t) and t["fixed"] == t["ends"] for t in next_items) == 16
            row = [
                panel.title() if size == "32" else "",
                f"Qwen3-{size}B",
                c,
                lost,
                f"{100 * lost / c:.2f}",
                repeat,
                f"{sum(map(flip, next_items))}/{len(next_items)}",
                both,
                f"{errors}/{2 * c}",
            ]
            yield " & ".join(map(str, row)) + r" \\"


def main(run, dest):
    head = r"""\begin{table*}[!t]
\centering
\tablebodyfont
\setlength{\tabcolsep}{2.2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}
\toprule
Task & Model & $C$ & $L$ & $L/C$ & Repeat & Next & Both & Errors \\"""
    foot = r"""\bottomrule
\end{tabular*}
\caption{After a correct first-sufficiency probe. Of $C$ eligible pairs with a correct probe, $L$ flip (rate in percent). Repeat counts those $L$ flips reproduced with identical answer instructions on both branches. Next gives $L/C$ restricted to requests made immediately at first sufficiency. Both counts pairs with two wrong answers. Errors counts wrong branches out of $2C$. Only the two Qwen policies have eligible pairs under the primary prompt.}
\label{tab:transfer_harm}
\end{table*}"""
    content = "\n".join([head, *aggregate(run / "reply_transfer/requests.jsonl.gz"), foot])
    (dest / "table_transfer_harm.tex").write_text(content + "\n", encoding="utf8")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
