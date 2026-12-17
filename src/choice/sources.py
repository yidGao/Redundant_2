"""Enumerate all source deletions, including zero-eligible sources."""

from pathlib import Path
import csv, json

BASE = Path(__file__).resolve().parent


def loo(title, groups, total):
    assert len(groups) == 24
    E, F = [total.get(k, 0) for k in ("E", "F")]
    for k in "EF":
        assert sum(x.get(k, 0) for x in groups.values()) == total.get(k, 0)
    d = []
    for label, drop in (
        [("all", [])] + [(a, [a]) for a in groups] + [("both", ["002_Titanic", "021_Telco"])]
    ):
        n = E - sum(groups[x].get("E", 0) for x in drop)
        f = F - sum(groups[x].get("F", 0) for x in drop)
        assert 0 <= f <= n
        d.append(dict(policy=title, exclude=label, F=f, E=n, percent=f * 100 / n if n else None))
    v = [(r["percent"], r["exclude"], r["F"], r["E"]) for r in d[1:-1] if r["E"]]
    if v:
        print(
            title,
            F,
            E,
            sum(r.get("F", 0) > 0 for r in groups.values()),
            "sources",
            "%.2f %s" % min(v)[:2],
            "%.2f %s" % max(v)[:2],
            d[-1]["F"],
            d[-1]["E"],
        )
    else:
        print(title, "no pairs")
    return d


def csvout(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def baseline():
    path = BASE.parent / "reply_transfer/counts.json"
    d = json.loads(path.read_bytes())
    items = []
    for name, val in d.items():
        if name.endswith("_pages"):
            items.extend(loo(name, val["by_scene"], val["total"]))
    csvout(BASE / "source_deletions.csv", items)


if __name__ == "__main__":
    baseline()
