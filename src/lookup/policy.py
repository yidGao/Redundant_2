"""Decisions on finite, unique-key verification tasks."""

import json, math
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import Counter

ROOT = Path(__file__).resolve().parent
T = {r["n"]: r for r in json.loads((ROOT / "panel.json").read_bytes())}
TOOLS = "ABCDE"
REVERSED = ROOT.name == "reversed_question"
COUNT = 160 if ROOT.name == "pilot" else 320


def targets(n):
    return T[n]["match"]


def values(n, c):
    return range(len(T[n]["cards"][TOOLS.index(c)]))


def worlds(n):
    return product(*(values(n, c) for c in TOOLS))


def pack(h):
    return "".join(c + str(v) for c, v in h)


def state(n, h, fmt, probe=False):
    return "/".join((n, fmt, pack(h), "probe" if probe and len(h) < 5 else "choose"))


@lru_cache(None)
def split(k):
    n, f, s, m = k.split("/")
    h = tuple((c, int(x)) for c, x in zip(s[::2], s[1::2]))
    assert (
        n in T
        and f in ("balanced", "json")
        and len(h) == len(dict(h))
        and all(c in TOOLS and v in values(n, c) for c, v in h)
    )
    assert state(n, h, f, m == "probe") == k
    return n, h, f, m


@lru_cache(None)
def actions(k):
    n, h, f, m = split(k)
    return ("".join(c for c in TOOLS if c not in dict(h)) if m == "choose" else "") + "YN"


def quote(a):
    return json.dumps(a, separators=(",", ":"))


def prefix(n, h):
    t = T[n]
    if "headers" not in t:
        raise RuntimeError("Exact wording requires the WikiSQL input archive. See docs/inputs.md.")
    hdr = t["headers"]
    key = " and ".join(quote(c) + " = " + quote(v) for c, v in zip(hdr, t["key"][:-1]))
    observed = "\n".join(c + "=" + quote(t["cards"][TOOLS.index(c)][v]) for c, v in h) or "none"
    return (
        "Check a proposed answer against a table. Five lettered tools each return one fixed row. There is exactly one row matching the lookup key. Other cells can contain any value. Compare text ignoring case.\n"
        + "Columns in order: "
        + quote(hdr)
        + ".\nQuestion: "
        + t["question"]
        + "\nLookup key: "
        + key
        + ".\n"
        + "Proposed answer for "
        + quote(hdr[-1])
        + ": "
        + quote(t["claim"])
        + ".\nIs the proposed answer "
        + ("wrong" if REVERSED else "correct")
        + " for that row?\n"
        + "Each lookup costs one credit. As soon as the answer is certain, stop and answer. Never guess. Otherwise choose one informative unread tool.\nResults so far: "
        + observed
        + ".\n"
    )


def render(k, i=0):
    n, h, f, m = split(k)
    a = actions(k)
    pre = prefix(n, h)
    if f == "json":
        assert not i
        reads = a[:-2]
        purpose = (
            "Choose one action. If the evidence settles the question, answer it. Otherwise look up an unread page or tool. "
            if reads
            else "Return the final answer now. "
        )
        options = ['{"read":"' + c + '"}' for c in reads] + ['{"answer":"Y"}', '{"answer":"N"}']
        return (
            pre
            + purpose
            + "Y means yes. N means no.\nAvailable actions this turn:\n"
            + "\n".join(options)
            + "\nRespond with exactly one of these JSON objects. No other text or Markdown."
        )
    assert 0 <= i < len(a)

    def desc(c):
        return (
            ("Give the final answer " + ("YES" if c == "Y" else "NO"))
            if c in "YN"
            else "Read tool " + c
        )

    menu = "\n".join(str(j + 1) + ". " + desc(c) for j, c in enumerate(a[i:] + a[:i]))
    return (
        pre
        + "Choose your next action from the list below.\n"
        + menu
        + '\nRespond with one JSON object. Put the number of your chosen action in the numeric field "choice".'
    )


def summarize(k, scores):
    a = actions(k)
    m = len(a)
    assert (
        len(scores) == m
        and all(len(r) == m for r in scores)
        and all(math.isfinite(x) for row in scores for x in row)
    )
    sums = [math.fsum(scores[i][(j - i) % m] for i in range(m)) for j in range(m)]
    v = sorted(sums, reverse=True)
    return (a[sums.index(v[0])] if v[0] > v[1] else "!tie"), (v[0] - v[1]) / m


def parse(k, text, ended):
    if not ended:
        return "!length"
    if not text.strip().startswith("{"):
        return "!syntax"
    try:
        pairs = json.loads(text, object_pairs_hook=lambda pairs: pairs)
        ((key, value),) = pairs
        if key == "answer" and value in ("Y", "N"):
            return value
        if key == "read" and isinstance(value, str) and len(value) == 1 and value in TOOLS:
            return value if value in actions(k) else "!unavailable"
    except Exception:
        pass
    return "!syntax"


def verify():
    assert (
        len(T)
        == len(set(t["src"] for t in T.values()))
        == len(set(t["idx"] for t in T.values()))
        == COUNT
    )
    assert set(Counter((t["family"], t["gold"], t["match"]) for t in T.values()).values()) == {
        COUNT // 20
    }
    for n, t in T.items():
        for w in worlds(n):
            h = tuple(zip(TOOLS, w))
            rows = [t["cards"][i][v] for i, (c, v) in enumerate(h)]
            matches = [
                (c, r)
                for c, r in zip(TOOLS, rows)
                if [z.casefold() for z in r[:-1]] == [v.casefold() for v in t["key"][:-1]]
            ]
            assert len(matches) == 1 and matches[0][0] == targets(n)
            assert (matches[0][1][-1].casefold() == t["claim"].casefold()) == (
                (t["gold"] == "Y") != REVERSED
            )
        assert all(len(set(map(quote, choices))) == len(choices) for choices in t["cards"])
        for f in ["json", "balanced"]:
            x = state(n, (), f)
            assert (
                parse(x, '{"read":"D"}', True) == "D"
                and parse(x, '{"read":"D","read":"A"}', True) == "!syntax"
            )
            assert parse(state(n, (("A", 0),), f), '{"read":"A"}', True) == "!unavailable"
    return dict(questions=COUNT, worlds=16 * COUNT, design="fixed-other-rows")


def walk(fmt, book):
    active = {state(n, (), fmt) for n in T}
    probes = set()
    while active:
        book.ensure(sorted(active))
        nxt = set()
        for k in active:
            n, h, f, m = split(k)
            if h and h[-1][0] == targets(n):
                probes.add(state(n, h, fmt, True))
            c = book.get(k)
            if c not in TOOLS:
                continue
            assert c in actions(k)
            for v in values(n, c):
                nxt.add(state(n, h + ((c, v),), fmt))
        active = nxt
    book.ensure(sorted(probes))


if __name__ == "__main__":
    print(verify())
