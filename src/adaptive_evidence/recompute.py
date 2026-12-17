"""CPU replay of archived scores, all six conditions and the exact policy costs."""

from pathlib import Path
import csv
import json
import sys
from tempfile import TemporaryDirectory
from check import verify
from evaluate import Replay, analyze
from secondary import measure
from diagnostics import audit as check_histories
from late_read import count_late
from structure import audit
from tasks import TASKS, manifest

ROOT = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_bytes())


def replay(folder):
    b = Replay(folder / "scores.jsonl.gz")
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        summary = analyze(b, output=d)
        assert summary == load(folder / "summary.json")
        assert load(d / "by_goal.json") == load(folder / "by_goal.json")
        extra = measure(d / "episodes.jsonl.gz")
        assert extra == load(folder / "secondary.json")
        assert check_histories(folder / "scores.jsonl.gz", d / "episodes.jsonl.gz") == load(
            folder / "diagnostics.json"
        )
        assert count_late(folder / "scores.jsonl.gz", d / "episodes.jsonl.gz") == load(
            folder / "late.json"
        )
        for arm, r in summary["arms"].items():
            s = extra["metrics"]["all"][arm]
            assert (r["correct"], r["success"], r["correct_BA"], r["reads"]) == (
                s["acc"],
                s["supported"],
                s["ba"],
                s["mean_reads"],
            )
        for comp in summary["pairs"].values():
            assert comp["loss_insufficient"] + comp["loss_supported_wrong"] == comp["success_loss"]
        print(folder.name, summary["physical_prompts"], "unique prompts, matched all results")
        if "--episodes" in sys.argv:
            out = Path(folder.name + "_episodes.jsonl.gz")
            with out.open("xb") as f:
                f.write((d / "episodes.jsonl.gz").read_bytes())
    return len(b.data)


if __name__ == "__main__":
    panel = manifest()
    assert load(ROOT / "panel.json") == panel
    checks = verify()
    with (ROOT / "structure.csv").open(encoding="utf-8") as f:
        published = {r["task"]: r for r in csv.DictReader(f)}
    assert set(published) == set(TASKS)
    for item in panel["tasks"]:
        name = item["name"]
        independent = audit(TASKS[name], item["truth"])
        assert independent["adaptive"] == checks["optimal_cost"][name]
        assert all(str(v) == published[name][k] for k, v in independent.items())
    print(
        len(TASKS),
        "goals,",
        checks["partial_states"],
        "partial assignments, exact query costs reproduced",
    )
    folders = ["qwen8", "qwen32", "mistral", "qwen8_action", "mistral_action", "qwen32_action"]
    if "--model" in sys.argv:
        one = sys.argv[sys.argv.index("--model") + 1]
        assert one in folders
        folders = [one]
    print("Total unique prompts", sum(replay(ROOT / m) for m in folders))
