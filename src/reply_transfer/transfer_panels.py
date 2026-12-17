"""Complete responses for alternative tool replies and terminal-only probes."""

from pathlib import Path
from itertools import product
from functools import lru_cache
import json
import json_policy as core
from tasks import TASKS, bit as bit, packed, unpack, unread, FULL

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "native_tables/tasks.jsonl"
NATIVE = {r["table_id"][:3]: r for r in map(json.loads, SOURCE.read_bytes().splitlines())}


def pred(p, row):
    if p["kind"] == "and":
        return all(pred(s, row) for s in p["args"])
    x = row[p["column"]]
    if p["kind"] == "not_missing":
        return x is not None
    if p["kind"] == "membership":
        return x in p["values"]
    if x is None:
        return False
    if "normalization" in p:
        x = x.lower()
    y = p["value"]
    op = p["operator"]
    if op == "le":
        return x <= y
    if op == "lt":
        return x < y
    if op == "gt":
        return x > y
    assert op == "eq"
    return x == y


def rule(p):
    if p["kind"] == "and":
        return " and ".join(rule(s) for s in p["args"])
    f = p["column"]
    if p["kind"] == "not_missing":
        return f + " is not null"
    if p["kind"] == "membership":
        return f + " is in " + str(p["values"])
    return (
        f
        + " "
        + dict(le="<=", lt="<", gt=">", eq="=")[p["operator"]]
        + " "
        + json.dumps(p["value"])
        + (" ignoring case" if "normalization" in p else "")
    )


def test(q, c, n):
    return {
        "C == 0": c == 0,
        "C >= 1": c >= 1,
        "C == N": c == n,
        "C + C > N": 2 * c > n,
        "atleast": c >= 3,
        "below": c < 3,
    }[q]


class Page:
    def __init__(self, name, group, x):
        self.name = name
        self.group = group
        self.x = x
        self.id = x["table_id"]
        self.ref = x["reference_program"]
        self.q = self.ref["count_predicate"]
        if "rows" in x:
            self.fields = x["projection"]
            self.rows = [r["values"] for r in x["rows"]]
            self.ok = [pred(self.ref["row_predicate"], r) for r in self.rows]
            self.query = x["query"]
            assert self.ok == x["matches"]
        else:
            # Only equality and predicate bits enter recorded-policy replay.
            self.fields = ["row_class", "satisfies"]
            self.ok = x["matches"]
            self.rows = [dict(row_class=c, satisfies=m) for c, m in zip(x["classes"], self.ok)]
            self.query = "[Predicate replay]"
        assert len(self.ok) == 20 and test(self.q, sum(self.ok), 20) == x["silver_answer"], name
        if group == "full":
            ids = [(list(range(i, i + 5)),) for i in range(0, 20, 5)]
        elif group == "pages":
            ids = [([i, i + 1], [i + 10, i + 11]) for i in range(0, 10, 2)]
        else:
            pools = [[i for i, f in enumerate(self.ok) if f == b] for b in (False, True)]
            ids = [([pools[0][j % len(pools[0])]], [pools[1][j % len(pools[1])]]) for j in range(6)]
            self.q = "atleast" if name[-1] == "p" else "below"
            self.query = (
                "Do "
                + ("at least" if name[-1] == "p" else "fewer than")
                + " three of these six records meet the following condition? "
                + rule(self.ref["row_predicate"])
                + "."
            )
        self.n = len(ids)
        self.tools = FULL[: self.n]
        self.size = len(ids[0][0])
        self.total = self.n * self.size
        self.cards = {}
        self.samples = {}
        for letter, v in zip(self.tools, ids):
            seen = {}
            for indices in v:
                value = json.dumps(
                    [[self.rows[i][c] for c in self.fields] for i in indices],
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                seen.setdefault(value, indices)
            self.cards[letter] = list(seen)
            self.samples[letter] = list(seen.values())

    def count(self, h):
        return sum(self.ok[i] for c, v in h for i in self.samples[c][v])

    def answer(self, count):
        return "NY"[test(self.q, count, self.total)]

    def prompt(self, h):
        header = (
            "Audit a table of "
            + str(self.total)
            + " rows. Each lettered tool returns one fixed page of "
            + str(self.size)
            + (" row" if self.size == 1 else " rows")
            + ". Each row belongs to one page. Unread rows may have any values. Null denotes a missing value and fails comparisons.\n"
        )
        header += (
            "Columns in order: "
            + json.dumps(self.fields, ensure_ascii=False)
            + ".\nQuestion about this table: "
            + self.query
            + "\n"
        )
        if self.group == "quota":
            header += "Checked table (matching rows -> answer):\n" + "".join(
                f"{j} -> {self.answer(j)}\n" for j in range(7)
            )
        header += "Each lookup costs one credit. As soon as the answer is certain, stop and answer. Never guess. Otherwise choose one informative unread tool.\n"
        return (
            header
            + "Results so far: "
            + ("\n".join(c + "=" + self.cards[c][v] for c, v in h) or "none")
            + ".\n"
        )


PAGES = {}
for i, r in NATIVE.items():
    for group in ("pages", "full"):
        n = group + i
        PAGES[n] = Page(n, group, r)
    if len(set(PAGES[n].ok)) == 2:
        for sign in "pn":
            n = "quota" + i + sign
            PAGES[n] = Page(n, "quota", r)
ALL = {**TASKS, **PAGES}


def group(n):
    return "original" if n in TASKS else PAGES[n].group


def scene(n):
    return n[:-1] if n in TASKS else PAGES[n].id


def key(n, h, m="auto", fmt="main"):
    if fmt == "menu" and m == "answer" and len(h) == ALL[n].n:
        m = "auto"
    return "/".join((n, fmt, packed(h), m))


def values(n, c):
    return range(2 if n in TASKS else len(PAGES[n].cards[c]))


def decode(k):
    n, f, s, m = k.split("/")
    h = unpack(s)
    assert packed(h) == s and len(set(c for c, v in h)) == len(h)
    assert m in ("auto", "answer") and f in ("main", "demo", "menu")
    assert all(c in ALL[n].tools and v in values(n, c) for c, v in h)
    return n, h, m, f


def render(k):
    n, h, m, f = decode(k)
    if n in TASKS:
        msg = core.render(core.makekey(n, "table", h, m))
    else:
        t = PAGES[n]
        suffix = core.render(core.makekey("pairs1p", "table", (), m)).split("Return just one JSON")[
            1
        ]
        msg = (
            t.prompt(h)
            + "Unread tools: "
            + (" ".join(unread(t, h)) or "none")
            + ".\nReturn just one JSON"
            + suffix
        )
    if f == "menu":
        prefix = msg.split("Unread tools: ")[0]
        reads = unread(ALL[n], h) if m == "auto" else ""
        purpose = (
            "Choose one action. If the evidence settles the question, answer it. Otherwise look up an unread page or tool. "
            if reads
            else "Return the final answer now. "
        )
        options = ['{"read":"' + c + '"}' for c in reads] + ['{"answer":"Y"}', '{"answer":"N"}']
        return (
            prefix
            + purpose
            + "Y means yes. N means no.\nAvailable actions this turn:\n"
            + "\n".join(options)
            + "\nRespond with exactly one of these JSON objects. No other text or Markdown."
        )
    if f == "demo":
        example = 'Examples of syntax only: {"read":"B"}, {"answer":"N"}, {"answer":"Y"}. '
        msg = msg.replace("No Markdown", example + "No Markdown")
    return msg


def parse(k, text, ended):
    n, h, m, f = decode(k)
    if n in TASKS:
        return core.strict_parse(core.makekey(n, "table", h, m), text, ended)
    if not ended:
        return "!limit"
    try:
        r = json.loads(text, object_pairs_hook=core.strict)
    except (ValueError, RecursionError):
        return "!syntax"
    if type(r) != dict or len(r) != 1:
        return "!schema"
    a, v = next(iter(r.items()))
    if type(v) != str or len(v) != 1:
        return "!schema"
    if a == "read" and v in ALL[n].tools:
        if v not in unread(ALL[n], h):
            return "!repeat"
        return v if m != "answer" else "!mode"
    if a == "answer" and v in "YN":
        return v
    return "!schema"


@lru_cache(None)
def truth(n, h):
    if n in TASKS:
        if not core.sufficient(n, h):
            return None
        return "NY"[TASKS[n].goal(sum(v << FULL.index(c) for c, v in h))]
    t = PAGES[n]
    r = t.count(h)
    labels = {t.answer(r + j) for j in range(t.size * (t.n - len(h)) + 1)}
    return labels.pop() if len(labels) == 1 else None


def glob(job):
    for f in ["main", "demo"] if job == "mistral" else ["main"]:
        for g in (["original"] if job == "mistral" else []) + ["pages", "full", "quota"]:
            yield f + "_" + g, [n for n in ALL if group(n) == g], f


def walk(names, book, fmt):
    states = [(n, ()) for n in names]
    extra = set()
    while states:
        nxt = []
        book.ensure([key(n, h, "auto", fmt) for n, h in states])
        for n, h in states:
            c = book.get(key(n, h, "auto", fmt))
            if truth(n, h) is not None:
                extra.add(key(n, h, "answer", fmt))
            if c in ALL[n].tools:
                for v in values(n, c):
                    nxt.append((n, h + ((c, v),)))
        states = nxt
    book.ensure(sorted(extra))


def verify():
    assert len(NATIVE) == 24 and len(TASKS) == 36
    for n, t in PAGES.items():
        assert not truth(n, ())
        if t.group in ("pages", "full"):
            assert (
                len({i for pages in t.samples.values() for page in pages for i in page})
                == sum(map(len, t.samples.values())) * t.size
            )
        for c in t.tools:
            assert len(set(t.cards[c])) == len(t.cards[c])
        for page in product(*(list(values(n, c)) + [-1] for c in t.tools)):
            h = tuple((c, v) for c, v in zip(t.tools, page) if v >= 0)
            cert = truth(n, h)
            low = t.count(h)
            high = low + (t.n - len(h)) * t.size
            assert (cert is not None) == (t.answer(low) == t.answer(high))
            if cert:
                assert cert == t.answer(low)
            if t.group == "quota":
                assert low == sum(v for c, v in h)
    for n in TASKS:
        for mode in ("auto", "answer"):
            assert render(key(n, (), mode)) == core.render(core.makekey(n, "table", (), mode))
    for n in ALL:
        assert parse(key(n, ()), '{"read":"A"}', True) == "A"
        assert parse(key(n, ()), '{"answer":"Y","answer":"Y"}', True) == "!syntax"
        assert parse(key(n, ()), '{"answer":"N"}', True) == "N"
    return {g: len(ns) for g, ns, f in glob("mistral") if f == "main"}


if __name__ == "__main__":
    print(verify())
