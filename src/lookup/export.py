import gzip, json
import policy as b
from pathlib import Path

root = Path(__file__).resolve().parent
q = set()
with gzip.open(root / "prompts.jsonl.gz", "wt", encoding="utf8") as out:
    for file in sorted((root / "readback/complete").glob("*/decisions.jsonl")):
        for row in map(json.loads, file.read_bytes().splitlines()):
            d = row["data"]
            k = d["key"]
            if k in q:
                continue
            q.add(k)
            for i in range(len(d.get("scores", [None]))):
                rec = dict(
                    key=k,
                    i=i,
                    user=b.render(k, i),
                    assistant_prefix='{"choice":' if "scores" in d else "",
                )
                out.write(json.dumps(rec, ensure_ascii=True) + "\n")
print(root.name, len(q), "unique decision keys")
