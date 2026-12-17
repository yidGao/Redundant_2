"""Explore a toy policy or replay Figure 2 using the separate decision archive."""

import argparse
import gzip
import json
from pathlib import Path

from src.paired import make, pack

DATA = Path(__file__).resolve().parent / "data"


def toy():
    """A determines the label. B is irrelevant, and the policy always reads C after B."""

    def certify(_, history):
        seen = dict(history)
        return "NY"[seen["A"]] if "A" in seen else None

    def decide(_, history):
        if len(history) < 3:
            return "ABC"[len(history)]
        seen = dict(history)
        return "NY"[seen["A"] ^ seen["B"]]

    _, pairs, _ = make(
        "example", "synthetic", 1, "ABCD", lambda n, c: range(2), certify, decide, certify
    )
    return [r for r in pairs if r["read"] == "B"]


def example():
    """The key is unique in the source panel. Read B after matching A, then compare continuations."""
    if not (DATA / "panels/pilot.json").exists():
        raise SystemExit("Unpack the separate data archive next to this script, then run again.")
    name = "w07963"
    record = next(
        t for t in json.loads((DATA / "panels/pilot.json").read_bytes()) if t["n"] == name
    )
    actions = {}
    with gzip.open(DATA / "pilot/q8/decisions.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)["data"]
            if item["key"].startswith(name + "/json/"):
                actions[item["key"]] = item["action"]

    def cert(_, history):
        matches = [
            record["cards"]["ABCDE".index(c)][i]
            for c, i in history
            if record["cards"]["ABCDE".index(c)][i][:-1] == record["key"][:-1]
        ]
        if not matches:
            return None
        assert len(matches) == 1
        return "Y" if matches[0][-1] == record["claim"] else "N"

    def act(task, h, mode="choose"):
        return actions[f"{task}/json/{pack(h)}/{mode}"]

    _, pairs, _ = make(
        name,
        record["id"],
        record["family"],
        "ABCDE",
        lambda _, c: range(len(record["cards"]["ABCDE".index(c)])),
        cert,
        act,
        lambda n, h: act(n, h, "probe"),
    )
    return [r for r in pairs if r["request"] == "A0B" and r["s0"] == r["s1"] == "C0"]


def show(r):
    print(f"After {r['first']}: certified answer {r['truth']}, separate probe {r['probe']}.")
    for b in ["0", "1"]:
        print(f"  {r['first']} -> B{b} -> {r['s' + b]} -> {r['r' + b]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recorded", action="store_true", help="Use the companion data for Figure 2"
    )
    args = parser.parse_args()
    if args.recorded:
        comparisons = example()
        print("Figure 2  |  Qwen3-8B, generated JSON  |  pilot lookup", comparisons[0]["n"])
        show(comparisons[0])
        print(f"{len(comparisons)} assignments of D and E give one visible comparison.")
        print("Both branches stop with D and E available.")
        assert all(x["B"] and x["open_end"] for x in comparisons)
    else:
        comparisons = toy()
        print("Synthetic illustration with a deliberately fallible policy.")
        show(comparisons[0])
        print("Both branches stop with D available.")
        print("Change the policy in toy() to test another behavior.")
