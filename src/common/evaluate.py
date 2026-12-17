import hashlib
import json


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def rows(path):
    with path.open("rb") as f:
        for b in f:
            if not b.endswith(b"\n"):
                raise ValueError("incomplete score line")
            x = json.loads(b)
            assert hashlib.sha256(canonical(x["data"]).encode()).hexdigest() == x["digest"]
            yield x["data"]
