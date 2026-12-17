"""Recompute all last-reply pairs, counts and coverage without model execution."""

from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from functools import lru_cache
import csv, json, gzip
import transfer_panels as p

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def lines(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def correct(x):
    return x in ("Y", "N")


def getdata(model, old):
    folder = BASE / "json_actions" / model if old else HERE / model
    alias = model.removesuffix("_menu")
    data = {}
    for d in lines(folder / "generations.jsonl.gz"):
        k = d["key"]
        if old:
            n, a, h, m = k.split("/")
            if a != "table" or n not in p.TASKS or m == "read":
                continue
            k = p.key(n, p.unpack(h), m)
        assert k not in data
        seq = d["emitted"]
        eos = {"mistral": {2}, "phi": {199999, 200020}}.get(alias, {151645})
        assert (seq[-1] in eos) == d["ended"] and not eos.intersection(seq[:-1])
        assert len(seq) <= 24 and (d["ended"] or len(seq) == 24)
        data[k] = p.parse(k, d["text"], d["ended"])
    return data


@lru_cache(None)
def cert(n, h):
    """Independent logical certificate from a truth set or extrema."""
    t = p.ALL[n]
    if n in p.TASKS:
        labels = {"NY"[t.goal(w)] for w in t.worlds if all(p.bit(w, c) == v for c, v in h)}
    else:
        m = sum(t.ok[i] for c, v in h for i in t.samples[c][v])
        lo = m
        hi = m + t.total - sum(len(t.samples[c][v]) for c, v in h)
        labels = {t.answer(lo), t.answer(hi)}
    r = next(iter(labels)) if len(labels) == 1 else None
    assert r == p.truth(n, h)
    return r


def audit(n, f, responses, old):
    t = p.ALL[n]
    readouts = set()

    def act(h, mode="auto", optional=False):
        k = p.key(n, h, mode, f)
        if optional and k not in responses:
            return "-"
        readouts.add(k)
        return responses[k]

    stats = Counter()
    pairs = []
    visited = set()

    def dfs(h):
        assert h not in visited
        visited.add(h)
        c = act(h)
        gold = cert(n, h)
        if not old and gold:
            act(h, "answer")
        if c not in t.tools:
            return
        children = [h + ((c, v),) for v in p.values(n, c)]
        if gold:
            first = next(h[:i] for i in range(len(h) + 1) if cert(n, h[:i]))
            after = [act(s) for s in children]
            assert all(cert(n, y) == gold for y in children)
            assert len(set(p.render(p.key(n, child, "auto", f)) for child in children)) == len(
                children
            )
            distinct = len(after) == 2
            elig = distinct and all(map(correct, after))
            flip = elig and after[0] != after[1]
            stats.update(R=1, D=int(distinct), E=int(elig), F=int(flip))
            stats["single"] += int(distinct and sum(map(correct, after)) == 1)
            stats["invalid_end"] += int(distinct and any(x.startswith("!") for x in after))
            rec = dict(
                goal=n,
                history=p.packed(h),
                tool=c,
                first=p.packed(first),
                truth=gold,
                ends=after,
                E=elig,
                F=flip,
            )
            if distinct and not old:
                probes = [act(s, "answer") for s in children]
                probe_ok = all(map(correct, probes))
                pf = probe_ok and probes[0] != probes[1]
                first_p = act(first, "answer")
                rec.update(probes=probes, initial_probe=first_p)
                stats.update(
                    probe_E=int(probe_ok),
                    probe_F=int(pf),
                    probe_C=int(probe_ok and first_p == gold),
                    probe_H=int(pf and first_p == gold),
                )
            if elig:
                a = act(first, "answer")
                near = act(h, "answer", optional=old)
                fixed = [act(s, "answer") for s in children]
                fixed_ok = all(map(correct, fixed))
                same = flip and fixed == after
                assert not flip or after.count(gold) == 1
                C = a == gold
                wrong = 2 - after.count(gold)
                spare = len(h) + 1 < t.n
                stats.update(
                    open_E=int(spare),
                    open_F=int(spare and flip),
                    open_C=int(spare and C),
                    open_H=int(spare and C and flip),
                )
                rec["open"] = spare
                if p.group(n) == "pages":
                    replies = [t.count(((c, v),)) for v in (0, 1)]
                    rec["last_matches"] = replies
                    stats["equal_matches"] += int(replies[0] == replies[1])
                    stats["equal_flips"] += int(replies[0] == replies[1] and flip)
                stats.update(
                    C=int(C),
                    H=int(C and flip),
                    bothwrong=int(C and wrong == 2),
                    wrong=wrong * int(C),
                    early_invalid=int(not correct(a)),
                    early_wrong=int(correct(a) and not C),
                    reverse=int(correct(a) and not C and flip),
                    rescued=after.count(gold) * int(correct(a) and not C),
                    all_fixed=int(fixed_ok),
                    same=int(same),
                    HC_fixed=int(C and fixed_ok),
                    Hsame=int(C and same),
                    immediate_C=int(C and first == h),
                    immediate_H=int(C and first == h and flip),
                    immediate_same=int(C and first == h and same),
                    near_C=int(near == gold),
                    near_H=int(near == gold and flip),
                )
                rec.update(
                    short=a, pre=near, fixed=fixed, H=bool(C and flip), Hsame=bool(C and same)
                )
            pairs.append(rec)
        for child in children:
            dfs(child)

    dfs(())
    # Enumerate complete cases separately. Equal projected pages have only one reply.
    for choices in product(*(p.values(n, c) for c in t.tools)):
        w = dict(zip(t.tools, choices))
        gold = cert(n, tuple(w.items()))
        h = ()
        while True:
            c = act(h)
            if c not in t.tools:
                break
            h = h + ((c, w[c]),)
        stats.update(
            cases=1,
            acc=int(c == gold),
            invalid=int(not correct(c)),
            reads=len(h),
            supported=int(c == gold and cert(n, h) == gold),
            early=int(correct(c) and not cert(n, h)),
        )
        if cert(n, h):
            assert cert(n, h) == gold
            first = next(h[:i] for i in range(len(h) + 1) if cert(n, h[:i]))
            if first != h:
                a = act(first, "answer")
                b = act(h, "answer")
                stats.update(
                    late_all=1,
                    late=int(correct(c)),
                    late_invalid=int(not correct(c)),
                    initial=int(a == gold and correct(c)),
                    harm=int(a == gold and correct(c) and c != gold),
                    initial_bad=int(correct(a) and a != gold and correct(c)),
                    gain=int(correct(a) and a != gold and c == gold),
                    matched=int(a == gold and correct(b) and correct(c)),
                    matched_harm=int(a == gold and correct(b) and b != gold and correct(c)),
                )
    assert stats["wrong"] == stats["H"] + 2 * stats["bothwrong"]
    return stats, pairs, readouts


def study(model, old=False):
    resp = getdata(model, old)
    used = set()
    panels = [("main_original", list(p.TASKS), "main")] if old else list(p.glob(model))
    if model == "phi" and panels[0][0] != "main_original":
        panels.insert(0, ("main_original", list(p.TASKS), "main"))
    if model.endswith("_menu"):
        panels = [
            ("menu_" + g, [n for n in p.ALL if p.group(n) == g], "menu")
            for g in ["original", "pages", "full", "quota"]
        ]
    for label, goals, f in panels:
        by = defaultdict(Counter)
        joined = []
        c = Counter()
        for n in goals:
            stats, rows, seen = audit(n, f, resp, old)
            c.update(stats)
            by[p.scene(n)].update(stats)
            joined.extend(rows)
            used.update(seen)
        for stat in "R E F C H Hsame immediate_H equal_flips probe_E probe_F open_E open_F".split():
            c[stat + "_scenes"] = sum(d[stat] > 0 for d in by.values())
        c["scenes"] = len(by)
        assert (
            len(joined) == c["R"] == len(set((v["goal"], v["history"], v["tool"]) for v in joined))
        )
        if old:
            previous = json.loads((BASE / "json_actions/last_read.json").read_bytes())[
                model + "_original"
            ]["table"]
            assert (c["R"], c["E"], c["F"], c["same"]) == tuple(
                previous["all"][k] for k in ["read", "eligible", "flip", "same_flip"]
            )
            assert {(x["goal"], x["history"], x["tool"], tuple(x["ends"])) for x in joined} == {
                (x["goal"], x["history"], x["tool"], tuple(x["ends"])) for x in previous["requests"]
            }
        robust = sum((v for s, v in by.items() if s[:3] not in ["004", "022"]), Counter())
        yield (
            model.removesuffix("_menu") + "_" + label,
            dict(
                total=dict(c),
                by_scene={k: dict(v) for k, v in by.items()},
                agree=dict(robust),
                requests=joined,
            ),
        )
    if not old:
        assert used == set(resp), (len(used), len(resp))


def compute():
    for model in ["qwen8", "qwen32"]:
        yield from study(model, True)
    for model in ["mistral", "q8", "q32", "phi", "phi_menu", "q8_menu", "mistral_menu"]:
        if not (HERE / model / "generations.jsonl.gz").exists():
            if (HERE / "counts.json").exists():
                raise FileNotFoundError(model)
            continue
        yield from study(model)


def shared_pairs(results):
    from itertools import combinations

    shared = {}
    for panel in ["original", "pages", "quota"]:
        by = {}
        for name, d in results.items():
            if not name.endswith("_" + panel):
                continue
            by[name] = {(x["goal"], x["history"], x["tool"]): x for x in d["requests"] if x["E"]}
        for m, n in combinations(sorted(by), 2):
            a, b = by[m], by[n]
            both = sorted(a.keys() & b.keys())
            assert all(a[k]["truth"] == b[k]["truth"] for k in both)
            flips = [k for k in both if a[k]["F"] and b[k]["F"]]
            same = [k for k in flips if a[k]["ends"] == b[k]["ends"]]
            earlier = [k for k in same if a[k]["H"] and b[k]["H"]]
            shared[m + " vs " + n] = dict(
                eligible=len(both),
                both_flip=len(flips),
                same=len(same),
                same_and_correct=len(earlier),
                same_by_source=dict(Counter(p.scene(k[0]) for k in same)),
            )
    return shared


def show(results):
    keys = "R D E F F_scenes C H Hsame wrong immediate_C immediate_H cases invalid late initial harm".split()
    print("panel", *keys)
    for k, d in results.items():
        print(k, *(d["total"].get(x, 0) for x in keys))


def scene_rows(results):
    for name, d in results.items():
        for s, x in d["by_scene"].items():
            out = {"model_panel": name, "scenario": s}
            for k in "R D E F C H Hsame wrong immediate_C immediate_H cases invalid late initial harm open_E open_F open_C open_H".split():
                out[k] = x.get(k, 0)
            for k in "probe_E probe_F probe_C probe_H".split():
                out[k] = "" if name.startswith("qwen") else x.get(k, 0)
            for ratio in ["E/R", "F/E", "F/R", "H/C"]:
                num, den = ratio.split("/")
                out[ratio] = round(out[num] / out[den], 6) if out[den] else ""
            yield out


if __name__ == "__main__":
    print(p.verify())
    results = dict(compute())
    show(results)
    if (HERE / "counts.json").is_file():
        assert json.loads((HERE / "shared.json").read_bytes()) == shared_pairs(results)
        assert json.loads((HERE / "counts.json").read_bytes()) == {
            k: {a: b for a, b in v.items() if a != "requests"} for k, v in results.items()
        }
        assert list(lines(HERE / "requests.jsonl.gz")) == [
            dict(condition=k, **x) for k, v in results.items() for x in v["requests"]
        ]
        with (HERE / "scenes.csv").open(encoding="utf8", newline="") as f:
            assert list(csv.DictReader(f)) == [
                {k: str(v) for k, v in row.items()} for row in scene_rows(results)
            ]
        print("Reproduced every stored pair, panel and scene count.")
