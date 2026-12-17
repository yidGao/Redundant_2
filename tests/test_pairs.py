"""Small deterministic policies test the same logic used by the full study."""

import unittest
from src.paired import make, summarize


def run(policy, probe="N"):
    """Only A settles the label. Every other tool has two possible replies."""

    def certify(_, h):
        return "N" if "A" in dict(h) else None

    return make(
        "toy",
        "test",
        1,
        "ABCD",
        lambda n, c: range(1 if c == "A" else 2),
        certify,
        lambda n, h: policy(dict(h)),
        lambda n, h: probe,
    )


def counts(policy, probe="N"):
    _, pairs, _ = run(policy, probe)
    return summarize([x for x in pairs if x["read"] == "B"])


def decide(h):
    if "A" not in h:
        return "A"
    if "B" not in h:
        return "B"
    if "C" not in h:
        return "C"
    return "Y" if h["B"] else "N"


class TestPairs(unittest.TestCase):
    def test_same_later_evidence(self):
        episodes, pairs, reached = run(decide)
        self.assertEqual(len(episodes), 8)
        self.assertEqual(reached, 3)
        b = [x for x in pairs if x["read"] == "B"]
        self.assertEqual(len(b), 4)
        self.assertTrue(all(x["k"] == 2 and x["open_end"] and x["same"] and x["B"] for x in b))
        self.assertEqual(len(set((x["request"], x["s0"], x["s1"]) for x in b)), 2)
        self.assertEqual(counts(decide)["same_B"], 4)
        self.assertEqual(counts(decide)["E"], 0)

    def test_probe_changes_interpretation_only(self):
        correct, wrong, invalid = [counts(decide, p) for p in ("N", "Y", "!syntax")]
        self.assertEqual([d["B"] for d in (correct, wrong, invalid)], [4, 4, 4])
        self.assertEqual(correct["loss"], 4)
        self.assertEqual(wrong["gain"], 4)
        self.assertEqual(invalid.get("P", 0), 0)

    def test_invalid_branch(self):
        x = counts(lambda h: "!syntax" if h.get("B") else decide(h))
        self.assertEqual(x["N"], 4)
        self.assertEqual(x["V"], 0)
        self.assertEqual(x["B"], 0)

    def test_immediate_is_not_a_later_read(self):
        x = counts(lambda h: ("Y" if h["B"] else "N") if "B" in h else decide(h))
        self.assertEqual(x["F"], 4)
        self.assertEqual(x.get("same", 0), 0)

    def test_one_branch_continues(self):
        x = counts(lambda h: "Y" if h.get("B") else decide(h))
        self.assertEqual(x["mixed_B"], 4)
        self.assertEqual(x.get("same", 0), 0)

    def test_different_paths(self):
        def policy(h):
            if "B" not in h:
                return decide(h)
            tool = "C" if h["B"] else "D"
            return tool if tool not in h else ("Y" if h["B"] else "N")

        self.assertEqual(counts(policy)["diff_B"], 4)

    def test_no_redundant_request(self):
        _, pairs, n = run(lambda h: "A" if not h else "N")
        self.assertEqual((n, pairs), (0, []))

    def test_double_error_is_not_a_flip(self):
        x = counts(lambda h: "Y" if "B" in h else decide(h))
        self.assertEqual((x["B"], x["bothWrong"], x["loss"]), (0, 4, 8))


if __name__ == "__main__":
    unittest.main()
