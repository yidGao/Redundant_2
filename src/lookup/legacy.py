"""Retrospective analysis of archived policies with common world couplings."""

import gzip, json, sys
from outcomes import ROOT, group_run, write
from paired import make
from evaluate import rows

local = ROOT.parent / "choice"
sys.path.insert(0, str(local))
import common as b

p = b.p
prev = ROOT.parent


def records(model, old=False):
    folder = (
        prev / "json_actions" / ("qwen" + model[1:]) if old else prev / "reply_transfer" / model
    )
    scores = {}
    for d in map(json.loads, gzip.open(folder / "generations.jsonl.gz")):
        k = d["key"]
        if old:
            n, arm, x, m = k.split("/")
            if arm != "table" or m == "read" or n not in p.TASKS:
                continue
            k = p.key(n, p.unpack(x), m)
        assert k not in scores
        scores[k] = p.parse(k, d["text"], d["ended"])
    return scores


def run():
    audit = json.loads((prev / "reply_transfer/counts.json").read_bytes())
    results = {}
    for model in ["q8", "mistral", "q32", "phi"]:
        for fmt in ["balanced", "menu", "main"]:
            if (
                fmt == "balanced"
                and model not in ("q8", "mistral")
                or fmt == "menu"
                and model == "q32"
            ):
                continue
            if fmt == "balanced":
                path = local / "readback/complete" / model
                data = {r["key"]: r["action"] for r in rows(path / "decisions.jsonl")}

                def get(n, h, m):
                    return data.get(b.state(n, h, m == "answer"), "-")
            else:
                data = records(model + ("_menu" if fmt == "menu" else ""))
                if fmt == "main" and model in ("q8", "q32"):
                    data.update(records(model, True))

                def get(n, h, m):
                    return data.get(p.key(n, h, m, fmt), "-")

            for panel in ["original", "pages", "quota"]:
                if fmt == "balanced" and panel == "quota":
                    continue

                def one(n):
                    def choose(n, h):
                        v = get(n, h, "auto")
                        assert v != "-", (model, fmt, n, h)
                        return v

                    tag = p.ALL[n].family if n in p.TASKS else panel
                    return make(
                        n,
                        p.scene(n),
                        tag,
                        p.ALL[n].tools,
                        p.values,
                        p.truth,
                        choose,
                        lambda n, h: get(n, h, "answer"),
                    )

                name = "_".join([model, fmt, panel])
                val = group_run(name, [n for n in p.ALL if p.group(n) == panel], one)
                if name in audit:
                    ref = audit[name]["total"]
                    assert val["R"] == ref.get("R", 0) and val["total"]["req"] == ref.get("D", 0)
                    for key in "EF":
                        assert val["total"][key + "_requests"] == ref.get(key, 0)
                results[name] = val
    return results


if __name__ == "__main__":
    write("previous", run())
