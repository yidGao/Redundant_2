"""Replay every deterministic trajectory, pairing complete worlds differing only at the certified read."""

from pathlib import Path
import json, csv
from collections import Counter
from evaluate import rows
import policy as a
from paired import make, summarize

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "statistics"
OUTPUT.mkdir(exist_ok=True)


def emit(file, arr):
    if not arr:
        return
    with (OUTPUT / (file + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for x in arr for k in x)))
        w.writeheader()
        w.writerows(arr)


def group_run(label, names, one, source_summary=True):
    ep = []
    pairs = []
    R = 0
    for n in names:
        t, v, m = one(n)
        ep.extend(t)
        pairs.extend(v)
        R += m
    emit(label + "_worlds", ep)
    emit(label + "_pairs", pairs)
    out = {
        "name": label,
        "R": R,
        "episodes": len(ep),
        **{
            k: sum(e[k] for e in ep)
            for k in ["reads", "valid", "correct", "early", "supported", "late"]
        },
    }
    out["total"] = summarize(pairs)
    out["open"] = summarize([x for x in pairs if x["k"] > 0])
    out["closed"] = summarize([x for x in pairs if x["k"] == 0])
    for k in range(1, 5):
        out["k" + str(k)] = summarize([x for x in pairs if x["k"] == k])
    for k in sorted({e["family"] for e in ep}):
        out["group_" + str(k)] = summarize([x for x in pairs if x["k"] and x["family"] == k])
    if source_summary:
        emit(
            label + "_sources",
            [
                dict(source=src, **summarize([x for x in pairs if x["k"] and x["source"] == src]))
                for src in sorted(set(e["source"] for e in ep))
            ],
        )
    x = out["open"]
    print(
        label,
        " ".join(
            str(x.get(k, 0))
            for k in "req N E F V B both both_B same same_B sources B_sources same_B_sources prior P loss gain".split()
        ),
    )
    return out


def run_new(directory=None):
    results = {}
    directory = directory or ROOT / "readback/complete"
    for job in ["q8", "mistral"]:
        sub = directory / job
        if not (sub / "decisions.jsonl").exists():
            continue
        scores = {}
        count = Counter()
        for r in rows(sub / "decisions.jsonl"):
            k = r["key"]
            f = a.split(k)[2]
            act = (
                a.summarize(k, r["scores"])[0]
                if f == "balanced"
                else a.parse(k, r["text"], r["ended"])
            )
            assert r["action"] == act and k not in scores
            count[f] += len(r.get("scores", [0]))
            scores[k] = act

        class Reader:
            seen = set()

            def get(self, k):
                return scores[k]

            def ensure(self, keys):
                for k in keys:
                    assert k in scores, k
                self.seen.update(keys)

        book = Reader()
        for fmt in ["balanced", "json"]:
            if fmt not in count:
                continue
            a.walk(fmt, book)

            def one(n):
                t = a.T[n]
                return make(
                    n,
                    t["id"],
                    t["family"],
                    a.TOOLS,
                    a.values,
                    lambda n, h: t["gold"] if t["match"] in dict(h) else None,
                    lambda n, h: scores[a.state(n, h, fmt)],
                    lambda n, h: scores[a.state(n, h, fmt, True)],
                )

            key = job + "_" + fmt
            results[key] = group_run(key, list(a.T), one)
            assert results[key]["episodes"] == 16 * a.COUNT
        assert set(scores) == book.seen
        if (sub / "summary.json").exists():
            v = json.loads((sub / "summary.json").read_bytes())
            assert v["verified"] and v["headline"] == dict(count=count, states=len(scores))
    return results


def write(name, d):
    (OUTPUT / (name + ".json")).write_text(
        json.dumps(d, indent=1, sort_keys=True, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    write("wiki", run_new())
