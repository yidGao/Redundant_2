"""Check when an autonomous trajectory passes the first sufficient history."""

import gzip, json, sys
from pathlib import Path
from tasks import TASKS, ARMS
from collections import Counter, defaultdict


def count_late(scores, episodes):
    with gzip.open(scores, "rt", encoding="utf-8") as f:
        data = {x["key"]: x for x in map(json.loads, f)}
    per_task = defaultdict(Counter)
    events = defaultdict(set)
    cases = []
    with gzip.open(episodes, "rt", encoding="utf8") as f:
        for x in map(json.loads, f):
            records = {(e["arm"], e["policy"]): e for e in x["episodes"]}
            for a in ARMS:
                u, v = records[a, "auto"], records[a, "gate"]
                assert v["certain"]
                if u["early_stop"]:
                    assert v["history"].startswith(u["history"])
                    continue
                h = v["history"]
                assert u["history"].startswith(h)
                assert u["extra_reads"] == u["reads"] - v["reads"]
                if u["history"] == h:
                    assert u["answer"] == v["answer"]
                    continue
                q = per_task[u["task"], a]
                history = u["history"]
                path = [
                    data[u["task"] + "/" + a + "/" + history[:j]]
                    for j in range(0, len(history) + 1, 2)
                ]
                clean = all(
                    y["top_legal"]
                    and sum(z == max(y["scores"].values()) for z in y["scores"].values()) == 1
                    for y in path
                )
                g = v["correct"] and not u["correct"]
                r = u["correct"] and not v["correct"]
                changed = v["read_adaptive"]
                q.update(
                    extra=1,
                    saved_reads=u["extra_reads"],
                    g=int(g),
                    r=int(r),
                    reactive_gain=int(g and changed),
                    reactive_loss=int(r and changed),
                    legal_tie_free=int(clean),
                    legal_gain=int(g and clean),
                    legal_loss=int(r and clean),
                )
                if g:
                    events[a].add((u["task"], h))
                    if clean and a == "table" and changed and len(h) >= 4:
                        cases.append(
                            dict(
                                task=u["task"],
                                world=u["world"],
                                history=history,
                                stop=h,
                                early=v["answer"],
                                late=u["answer"],
                            )
                        )
    summary = {}
    for a in ARMS:
        total = Counter()
        scene = defaultdict(float)
        for n, t in TASKS.items():
            c = per_task[n, a]
            total.update(c)
            scene[n[:-1]] += (c["g"] - c["r"]) / len(t.worlds) / 2
        total.update(
            distinct_gain_prefixes=len(events[a]),
            positive_scenes=sum(z > 0 for z in scene.values()),
            negative_scenes=sum(z < 0 for z in scene.values()),
            tied_scenes=sum(z == 0 for z in scene.values()),
        )
        summary[a] = dict(total)
    return dict(
        summary=summary,
        by_task={n + "." + a: dict(c) for (n, a), c in per_task.items()},
        examples=cases,
    )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = Path(p)
        r = count_late(d / "scores.jsonl.gz", d / "episodes.jsonl.gz")
        print(d.name, r["summary"]["table"], r["examples"][:1])
