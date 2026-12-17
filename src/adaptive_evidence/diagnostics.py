"""Matched histories, decoding checks and response support. All descriptive."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import gzip
import json
from tasks import TASKS, ARMS, legal, unpack


def value(scores, options):
    return max(options, key=lambda q: scores[q])


def audit(scores, trajectories):
    prompts = defaultdict(dict)
    with gzip.open(scores, "rt", encoding="utf-8") as f:
        for s in f:
            row = json.loads(s)
            n, a, h = row["key"].split("/")
            assert a not in prompts[n, h]
            prompts[n, h][a] = row
    c = defaultdict(Counter)
    lengths = defaultdict(Counter)
    for (n, h), rs in prompts.items():
        t = TASKS[n]
        opts = legal(t, unpack(h))
        for a, b in combinations(ARMS, 2):
            if a not in rs or b not in rs:
                continue
            key = a + "_to_" + b
            x, y = rs[a], rs[b]
            delta = y["tokens"] - x["tokens"]
            lengths[key][str(delta)] += 1
            ax = value(x["scores"], opts)
            ay = value(y["scores"], opts)
            c[key].update(
                unique_matched=1,
                roots=int(h == ""),
                root_length_matches=int(h == "" and delta == 0),
                full=int(len(h) == 2 * t.n),
                length_matches=int(delta == 0),
                different_next=int(ax != ay),
                answer_read=int(ax in "YN" and ay not in "YN"),
                read_answer=int(ax not in "YN" and ay in "YN"),
                different_reads=int(ax not in "YN" and ay not in "YN" and ax != ay),
                different_labels=int(ax in "YN" and ay in "YN" and ax != ay),
                label_forced_changes=int(value(x["scores"], "YN") != value(y["scores"], "YN")),
            )
    for k, r in c.items():
        assert r["roots"] == 36 and r["full"] >= 3072
        assert (
            r["answer_read"] + r["read_answer"] + r["different_reads"] + r["different_labels"]
            == r["different_next"]
        )
    flags = defaultdict(Counter)
    pairs = defaultdict(Counter)
    example = {}
    with gzip.open(trajectories, "rt", encoding="utf-8") as f:
        for ln in f:
            row = json.loads(ln)
            n, w = row["task"], row["world"]
            t = TASKS[n]
            items = {r["arm"]: r for r in row["episodes"] if r["policy"] == "auto"}
            direct = {}
            for a in ARMS:
                x = items[a]
                h = x["history"]
                path = [prompts[n, h[:j]][a] for j in range(0, len(h) + 1, 2)]
                agree = all(y["top_legal"] for y in path)
                ties = any(
                    sum(z == max(y["scores"].values()) for z in y["scores"].values()) > 1
                    for y in path
                )
                direct[a] = agree and not ties
                flags[a].update(
                    n=1,
                    all_top_legal=int(agree),
                    any_tie=int(ties),
                    all_top_legal_no_tie=int(direct[a]),
                    zero=int(not h),
                    multi=int(len(h) >= 4),
                    early_success=int(x["early_success"]),
                    multi_early_success=int(len(h) >= 4 and x["early_success"]),
                    observed_adaptive=int(x["adaptive"]),
                    multi_read_adaptive=int(x["read_adaptive"]),
                    supported=int(x["success"]),
                    correct=int(x["correct"]),
                )
            for a, b in combinations(ARMS, 2):
                x, y = items[a], items[b]
                key = a + "_to_" + b
                ax = x["history"][::2] + x["answer"]
                ay = y["history"][::2] + y["answer"]
                k = next((i for i, (u, v) in enumerate(zip(ax, ay)) if u != v), None)
                trusted = direct[a] and direct[b]
                loss = x["success"] and not y["success"]
                win = y["success"] and not x["success"]
                early_loss = loss and y["early_stop"]
                first_tool_change = k is not None and ax[k] not in "YN" and ay[k] not in "YN"
                strict = (
                    a == "plain"
                    and x["multi"]
                    and x["early_success"]
                    and x["full_ok"]
                    and y["full_ok"]
                    and y["premature_wrong"]
                    and y["on_plain_ok"]
                )
                pairs[key].update(
                    n=1,
                    unchanged=int(k is None),
                    first_lookup_change=int(first_tool_change),
                    different_after_observation=int(k is not None and k > 0),
                    shared_unmasked_no_tie=int(trusted),
                    supported_loss=int(loss),
                    supported_win=int(win),
                    loss_before_decisive=int(early_loss),
                    loss_on_shared_unmasked_no_tie=int(trusted and loss),
                    win_on_shared_unmasked_no_tie=int(trusted and win),
                    strict=int(strict),
                    strict_both_multi=int(strict and y["multi"]),
                    strict_with_reactive_read=int(strict and x["read_adaptive"]),
                    strict_after_shared=int(strict and k is not None and k > 0),
                    strict_unmasked_no_tie=int(strict and trusted),
                )
                if strict:
                    rank = tuple(
                        map(
                            int,
                            [
                                k is not None and k > 0 and y["multi"] and x["read_adaptive"],
                                y["multi"] and x["adaptive"],
                                x["read_adaptive"],
                                k is not None and k > 0,
                                y["multi"],
                                trusted,
                            ],
                        )
                    )
                    if key not in example or rank > tuple(example[key]["rank"]):
                        example[key] = dict(
                            rank=list(rank), name=n, world=w, first_difference=k, x=x, y=y
                        )
    return dict(
        length_difference=lengths, matched=c, by_arm=flags, paired=pairs, illustrations=example
    )


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        p = Path(arg)
        result = audit(p / "scores.jsonl.gz", p / "episodes.jsonl.gz")
        print(json.dumps(result, ensure_ascii=True, sort_keys=True))
