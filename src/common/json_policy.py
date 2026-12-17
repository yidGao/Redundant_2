"""Free JSON actions on the original tasks and on a separate set of workflows."""

import json

EXTRA_KEYS = {
    "disagree1": "BFDEAC",
    "disagree2": "FEADCB",
    "disagree3": "FDABCE",
    "sequence1": "ADFCEB",
    "sequence2": "DEFCAB",
    "sequence3": "EFBCAD",
    "overlap1": "EAFBDC",
    "overlap2": "DFBEAC",
    "overlap3": "FBDAEC",
    "best1": "EFACBD",
    "best2": "ACEBFD",
    "best3": "BDAECF",
}
from tasks import TASKS, Task, ARMS, bit, unread, packed, unpack, Tree

NEW = {
    "disagree": ("inventory reconciliation", "meter audits", "calendar conflicts"),
    "sequence": ("onboarding stages", "course modules", "document processing"),
    "overlap": ("committee votes", "service health votes", "consensus annotations"),
    "best": ("room selection", "shift planning", "team availability"),
}


class Extra(Task):
    def count(self, w):
        b = [bit(w, x) for x in self.keys]
        if self.family == "disagree":
            return sum(b[i] ^ b[i + 1] for i in (0, 2, 4))
        if self.family == "sequence":
            for i in range(3):
                if not (b[i * 2] or b[i * 2 + 1]):
                    return i
            return 3
        if self.family == "overlap":
            return sum(b[i] + b[(i + 1) % 3] + b[3 + i] >= 2 for i in range(3))
        if self.family == "best":
            return max(sum(b[:3]), sum(b[3:]))
        raise ValueError


def extensions():
    result = {}
    for f, scenes in NEW.items():
        for j, scene in enumerate(scenes):
            ix = f + str(j + 1)
            k = EXTRA_KEYS[ix]
            pairs = ", ".join("(" + ", ".join(k[p : p + 2]) + ")" for p in (0, 2, 4))
            triples = ", ".join(f"({k[i]}, {k[(i + 1) % 3]}, {k[3 + i]})" for i in range(3))
            description = {
                "disagree": f"Three items have paired reports {pairs}. Each tool returns a 0 or 1 report. Count an item if its two reports disagree.",
                "sequence": f"Three stages have two alternative checks each, in this order: {pairs}. A stage passes when either or both checks return 1. Count consecutive passing stages from the beginning. At the first failed stage, stop counting and ignore later stages.",
                "overlap": f"Three items have overlapping sets of voters: {triples}. Each tool returns one vote, shared wherever that letter appears (1 = yes, 0 = no). Count each item with at least two yes votes.",
                "best": f"Two options have three items each: ({', '.join(k[:3])}) and ({', '.join(k[3:])}). Each tool reports whether its item is available (1 = yes, 0 = no). Count the available items in the option with more available items. If tied, use that common count.",
            }[f]
            for positive in (True, False):
                name = ix + ("p" if positive else "n")
                result[name] = Extra(
                    name, f, j, j + 1, positive, k, "Case: " + scene + ". " + description
                )
    return result


EXTRA = extensions()
ALL = {**TASKS, **EXTRA}
TREES = {n: Tree(t) for n, t in ALL.items()}


def blocks(job):
    assert job in ("json8", "json32a", "json32b")
    # A complete scenario stays on one worker, including controls and both polarities.
    for label, panel in [("original", TASKS), ("extension", EXTRA)]:
        sub = [
            name
            for name, t in panel.items()
            if job == "json8"
            or (
                t.scene < 3
                if panel is TASKS
                else (list(NEW).index(t.family) * 3 + t.scene) % 2 == 0
            )
            == (job == "json32a")
        ]
        yield label, sub


def makekey(name, guide, h, mode="auto"):
    return "/".join([name, guide, packed(h), mode])


def splitkey(key):
    n, a, s, m = key.split("/")
    assert a in ARMS and m in ("auto", "answer", "read")
    t = ALL[n]
    h = unpack(s)
    assert (
        packed(h) == s
        and len({c for c, v in h}) == len(h)
        and all(c in t.tools and v in (0, 1) for c, v in h)
    )
    return t, a, h, m


def render(key):
    t, a, h, m = splitkey(key)
    prefix = t.prompt(a, h).split("Reply with one letter.")[0]
    tools = " ".join(unread(t, h)) or "none"
    common = (
        "Unread tools: "
        + tools
        + ".\nReturn just one JSON object with one key and a string value. "
    )
    read = 'To call a tool, use key "read" with the letter of one unread tool. '
    ans = 'To finish, use key "answer" with "Y" for yes or "N" for no. '
    return (
        prefix
        + common
        + {
            "auto": read + ans,
            "read": "A lookup is required. " + read,
            "answer": "Return the final answer now. " + ans,
        }[m]
        + "No Markdown or code fences. Start with { and end with }.\nNext action?"
    )


def strict(pairs):
    if len(pairs) != 1:
        raise ValueError("arity or duplicate")
    return dict(pairs)


def parse(key, text, ended):
    s = text.strip()
    fence = chr(96) * 3
    for opening in [fence + "json", fence]:
        if s.startswith(opening + "\n") and s.endswith("\n" + fence):
            s = s[len(opening) + 1 : -4]
            break
    return strict_parse(key, s, ended)


def strict_parse(key, text, ended):
    t, _, h, m = splitkey(key)
    if not ended:
        return "!limit"
    try:
        r = json.loads(text, object_pairs_hook=strict)
    except (ValueError, RecursionError):
        return "!syntax"
    if type(r) != dict or len(r) != 1:
        return "!schema"
    k, v = next(iter(r.items()))
    if type(v) != str or len(v) != 1:
        return "!schema"
    if k == "read" and v in t.tools:
        if v not in unread(t, h):
            return "!repeat"
        return v if m != "answer" else "!mode"
    if k == "answer" and v in "YN":
        return v if m != "read" else "!mode"
    return "!schema"


def sufficient(n, h):
    tr = TREES[n]
    s = tr.all
    for c, v in h:
        s = tr.narrow(s, c, v)
    return tr.certain(s)


def walk(names, book):
    """Expand both replies to each successful read. The gate repairs only a timing conflict.
    Ended invalid generations never trigger a repair."""
    active = [(n, a, (), True, True) for n in names for a in ARMS]
    finals = {}
    while active:
        book.ensure([makekey(n, a, h) for n, a, h, au, ga in active])
        need = []
        for n, a, h, au, ga in active:
            action = book.get(makekey(n, a, h))
            if ga and not action.startswith("!") and (action in "YN") != sufficient(n, h):
                need.append(makekey(n, a, h, "answer" if sufficient(n, h) else "read"))
        book.ensure(need)
        new = {}
        for n, a, h, au, ga in active:
            action = book.get(makekey(n, a, h))
            for ix, keep in enumerate((au, ga)):
                if not keep:
                    continue
                c = action
                if ix == 1 and not c.startswith("!") and (c in "YN") != sufficient(n, h):
                    c = book.get(makekey(n, a, h, "answer" if sufficient(n, h) else "read"))
                if c in ALL[n].tools:
                    assert c in unread(ALL[n], h)
                    for v in (0, 1):
                        new.setdefault((n, a, h + ((c, v),)), [False, False])[ix] = True
                else:
                    finals[n, a, h, ix] = c
        active = [(*k, *v) for k, v in new.items()]
    # Control for the change to the answer-only wording on a late autonomous stop.
    # Use the same terminal instruction at both the first sufficient prefix and actual stop.
    reads = set()
    for (n, a, h, ix), c in finals.items():
        if ix:
            continue
        if sufficient(n, h):
            first = next(i for i in range(len(h) + 1) if sufficient(n, h[:i]))
            if first < len(h):
                for hist in (h[:first], h):
                    reads.add(makekey(n, a, hist, "answer"))
    book.ensure(sorted(reads))
    return finals


def episodes(names, book):
    finals = walk(names, book)
    for n in names:
        t = ALL[n]
        for a in ARMS:
            for w in t.worlds:
                r = {"goal": n, "guide": a, "w": w, "gold": "NY"[t.goal(w)]}
                for ix, policy in enumerate(("auto", "gate")):
                    h = ()
                    when = None
                    interventions = 0
                    while True:
                        d = sufficient(n, h)
                        if d and when is None:
                            when = len(h)
                        c = book.get(makekey(n, a, h))
                        if ix and not c.startswith("!") and (c in "YN") != d:
                            interventions += 1
                            c = book.get(makekey(n, a, h, "answer" if d else "read"))
                        if c not in t.tools:
                            break
                        h = h + ((c, bit(w, c)),)
                    assert finals[n, a, h, ix] == c
                    if ix and c in "YN":
                        assert when == len(h)
                    r[policy] = dict(
                        history=packed(h),
                        label=c,
                        first=when,
                        reads=len(h),
                        interventions=interventions,
                    )
                    if ix == 0:
                        r["late"] = d and when < len(h)
                        if r["late"]:
                            r["short"] = book.get(makekey(n, a, h[:when], "answer"))
                            r["long"] = book.get(makekey(n, a, h, "answer"))
                            r["first_history"] = packed(h[:when])
                yield r


def verify():
    import itertools

    assert len(TASKS) == 36 and len(EXTRA) == 24
    a, b = [dict(blocks("json32" + i)) for i in ("a", "b")]
    for k, v in blocks("json8"):
        assert set(v) == set(a[k]) | set(b[k]) and not set(a[k]) & set(b[k])
    for n, t in EXTRA.items():
        assert set(t.count(w) for w in t.worlds) == {0, 1, 2, 3}
        for w in t.worlds:
            v = [bit(w, x) for x in t.keys]
            p, q, r, s, u, z = v
            if t.family == "disagree":
                count = sum(sum(x) == 1 for x in ((p, q), (r, s), (u, z)))
            if t.family == "best":
                count = sorted([p + q + r, s + u + z])[-1]
            if t.family == "sequence":
                ok = [p + q > 0, r + s > 0, u + z > 0]
                count = sum(all(ok[:i]) for i in (1, 2, 3))
            if t.family == "overlap":
                count = sum(sorted(x)[1] for x in ((p, q, s), (q, r, u), (r, p, z)))
            assert count == t.count(w) and int((count >= t.k) == t.positive) == t.goal(w)
        for values in itertools.product((-1, 0, 1), repeat=t.n):
            h = tuple((c, v) for c, v in zip(t.tools, values) if v != -1)
            assert sufficient(n, h) == (
                len({t.goal(w) for w in t.worlds if all(bit(w, c) == v for c, v in h)}) == 1
            )
    root = makekey("pairs1p", "rule", ())
    for body, ans in [
        ('{"read":"A"}', "A"),
        (' {"answer":"N"}\n', "N"),
        ('{"answer":"Y","answer":"Y"}', "!syntax"),
        ('{"read":"G"}', "!schema"),
        ('{"answer":true}', "!schema"),
        ("Y", "!syntax"),
    ]:
        assert parse(root, body, True) == ans
    assert parse(makekey("pairs1p", "rule", (("A", 1),)), '{"read":"A"}', True) == "!repeat"
    assert parse(root, '{"read":"A"}', False) == "!limit"
    fmt = chr(96) * 3 + 'json\n{"read":"A"}\n' + chr(96) * 3
    assert parse(root, fmt, True) == "A" and strict_parse(root, fmt, True) == "!syntax"
    assert parse(root, "Here " + fmt, True) == "!syntax"
    return dict(original=len(TASKS), extension=len(EXTRA), new_states=len(EXTRA) * 3**6)
