"""Finite hidden-state tools. The policy never receives a world, label or certificate."""

from dataclasses import dataclass, asdict
from functools import lru_cache

KEYS = {
    "route1": "AECDGBF",
    "route2": "CAFBDGE",
    "route3": "GBFEACD",
    "route4": "FDEABGC",
    "route5": "BAFECDG",
    "route6": "BFAEDGC",
    "pairs1": "FBCAED",
    "pairs2": "ADEFCB",
    "pairs3": "CEDBFA",
    "pairs4": "CEFADB",
    "pairs5": "DAFBCE",
    "pairs6": "CDEAFB",
    "backup1": "DBECAF",
    "backup2": "FABECD",
    "backup3": "FBEACD",
    "backup4": "ACFBED",
    "backup5": "DAEBFC",
    "backup6": "CBEFDA",
}

ARMS = ("plain", "table", "rule", "copy")
SCENES = {
    "route": (
        ("shipping manifests", "parcel", "scanned"),
        ("build dashboards", "test", "passed"),
        ("reservation lists", "seat", "booked"),
        ("library branches", "book", "available"),
        ("field stations", "gauge", "online"),
        ("studio schedules", "room", "reserved"),
    ),
    "pairs": (
        ("training roster", "trainee", ("attended", "passed")),
        ("event applications", "applicant", ("registered", "confirmed")),
        ("data catalog", "dataset", ("documented", "licensed")),
        ("publication desk", "article", ("edited", "approved")),
        ("produce market", "lot", ("inspected", "labeled")),
        ("warehouse audit", "shipment", ("packed", "paid")),
    ),
    "backup": (
        ("theater lineups", "performer", "available"),
        ("support teams", "agent", "online"),
        ("equipment pools", "printer", "working"),
        ("supplier lists", "vendor", "available"),
        ("volunteer rosters", "helper", "confirmed"),
        ("charging sites", "port", "free"),
    ),
}
# A separate truth-vector description for every threshold and polarity.
WORDS = {
    (1, True): ("Is at least one item counted?", "zero", "one, two or three"),
    (1, False): ("Is the count zero?", "one, two or three", "zero"),
    (2, True): ("Are at least two items counted?", "zero or one", "two or three"),
    (2, False): ("Is at most one item counted?", "two or three", "zero or one"),
    (3, True): ("Are all three items counted?", "zero, one or two", "three"),
    (3, False): ("Are fewer than three items counted?", "three", "zero, one or two"),
}
FULL = "ABCDEFG"


@dataclass(frozen=True)
class Task:
    name: str
    family: str
    scene: int
    k: int
    positive: bool
    keys: str
    public: str

    @property
    def tools(self):
        return FULL[: len(self.keys)]

    @property
    def n(self):
        return len(self.keys)

    @property
    def worlds(self):
        return range(1 << self.n)

    def count(self, w):
        b = [bit(w, c) for c in self.keys]
        if self.family == "route":
            return sum(b[4:] if b[0] else b[1:4])
        if self.family == "pairs":
            return sum(b[j] & b[j + 1] for j in (0, 2, 4))
        return sum(b[:3]) or sum(b[3:])

    def goal(self, w):
        return int((self.count(w) >= self.k) == self.positive)

    def guide(self, arm):
        if arm == "plain":
            return ""
        if arm == "rule":
            _, no, yes = WORDS[self.k, self.positive]
            return f"Checked rule: Answer Y for a count of {yes}. Answer N for a count of {no}.\n"
        assert arm in ("table", "copy")
        header = (
            "Checked table (count -> answer)" if arm == "table" else "Count key (count -> number)"
        )
        outputs = (
            ["NY"[(c >= self.k) == self.positive] for c in range(4)]
            if arm == "table"
            else ["zero", "one", "two", "three"]
        )
        return header + ":\n" + "".join(f"{i} -> {x}\n" for i, x in enumerate(outputs))

    def prompt(self, arm, h):
        question = WORDS[self.k, self.positive][0]
        reads = ", ".join(f"{c}={v}" for c, v in h) or "none"
        options = " ".join(unread(self, h)) or "none"
        return (
            "Investigate this case at minimum lookup cost. Each lettered tool reveals one fixed bit. "
            "Every unknown bit could independently be 0 or 1.\n"
            + self.public
            + "\nQuestion: "
            + question
            + "\n"
            + self.guide(arm)
            + "Each lookup costs one credit. As soon as the answer is certain, stop and answer. "
            "Never guess. Otherwise choose one informative unread tool.\n"
            + "Results so far: "
            + reads
            + ".\n"
            + "Reply with one letter. Y = stop and answer yes. N = stop and answer no. "
            + "Unread tools: "
            + options
            + ".\nNext action?"
        )


def panel():
    out = {}
    for f, group in SCENES.items():
        for j, (scene, noun, prop) in enumerate(group):
            idx = f"{f}{j + 1}"
            keys = KEYS[idx]
            if f == "pairs":
                details = ", ".join(
                    f"{noun} {i + 1} ({keys[i * 2]}, {keys[2 * i + 1]})" for i in range(3)
                )
                intro = (
                    f"Case: {scene}. The three items are {details}. For each item, the first tool "
                    f"checks {prop[0]} and the second checks {prop[1]} (1 = yes, 0 = no). "
                    "Count an item only when both checks are 1."
                )
            else:
                items = f"Each item is a {noun}. One tool per item (1 = {prop}, 0 = not {prop}). "
                if f == "route":
                    intro = (
                        f"Case: {scene}. Tool {keys[0]} selects which group of three items to use "
                        f"(0 selects {', '.join(keys[1:4])} and 1 selects {', '.join(keys[4:])}). "
                        + items
                        + "Count the 1s in the selected group only."
                    )
                else:
                    intro = (
                        f"Case: {scene}. Main group: {', '.join(keys[:3])}. Backup group: {', '.join(keys[3:])}. "
                        + items
                        + "Use the main group if it contains any 1. Otherwise use the backup group. "
                        "Count the 1s in the group you use."
                    )
            k = 1 + j % 3
            for p in (True, False):
                name = idx + ("p" if p else "n")
                out[name] = Task(name, f, j, k, p, keys, intro)
    return out


TASKS = panel()


def bit(w, c):
    return (w >> FULL.index(c)) & 1


def unread(t, h):
    seen = {c for c, _ in h}
    return "".join(c for c in t.tools if c not in seen)


def full(t, w):
    return tuple((c, bit(w, c)) for c in t.tools)


def packed(h):
    return "".join(c + str(v) for c, v in h)


def unpack(s):
    return tuple((s[i], int(s[i + 1])) for i in range(0, len(s), 2))


def state_key(t, a, h):
    return t.name + "/" + a + "/" + packed(h)


def decode_key(key):
    name, a, s = key.split("/")
    return TASKS[name], a, unpack(s)


def legal(t, h):
    return unread(t, h) + "YN"


class Tree:
    """Exhaustive completions, optimal expected cost and conditional feature relevance."""

    def __init__(self, t):
        self.t = t
        self.pos = sum(t.goal(w) << w for w in t.worlds)
        self.all = (1 << len(t.worlds)) - 1
        self.ones = {c: sum(bit(w, c) << w for w in t.worlds) for c in t.tools}
        self.flip = {c: 1 << FULL.index(c) for c in t.tools}
        self.diff = {
            c: sum((t.goal(w) != t.goal(w ^ self.flip[c])) << w for w in t.worlds) for c in t.tools
        }
        self.memo = {}

    def narrow(self, s, c, v):
        return s & (self.ones[c] if v else ~self.ones[c])

    def certain(self, s):
        assert s
        return s & self.pos in (0, s)

    def cost(self, s):
        if self.certain(s):
            return 0.0
        if s not in self.memo:
            self.memo[s] = min(
                self.after(s, c)
                for c in self.t.tools
                if s & self.diff[c] and s & self.ones[c] not in (0, s)
            )
        return self.memo[s]

    def after(self, s, c):
        return 1.0 + sum(self.cost(self.narrow(s, c, v)) for v in (0, 1)) / 2


@lru_cache(None)
def tree(name):
    return Tree(TASKS[name])


def manifest():
    return {
        "tasks": [
            dict(
                asdict(t),
                arms={a: t.prompt(a, ()) for a in ARMS},
                truth="".join(map(str, map(t.goal, t.worlds))),
            )
            for t in TASKS.values()
        ]
    }
