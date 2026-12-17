"""Recover exact prompts from local source data, or replay the derived signatures offline."""

import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile

from src import panels

LOOKUPS = ("pilot", "heldout", "reversed_question")
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="utf8"
    )


def restore_lookups(run, archive=None, *, verify_panel=True):
    pilot, heldout, reverse = (run / n for n in LOOKUPS)
    if verify_panel:
        signatures = [read(ROOT / "data/panels" / f"{name}.json") for name in LOOKUPS[:2]]
    elif not archive:
        raise ValueError("Supply the WikiSQL source archive for independent construction.")
    if archive:
        # Extract the two test files by name. No external path from the archive is used.
        with tarfile.open(archive, mode="r:bz2") as tar:
            for name in ("test.jsonl", "test.tables.jsonl"):
                item = tar.getmember("data/" + name)
                if not item.isfile() or item.size > 250_000_000:
                    raise ValueError(f"Unexpected entry for {name}")
                with tar.extractfile(item) as src, (pilot / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        pool = panels.collect(pilot)
        initial = panels.select(pool, [], 8)
        confirmation = panels.select(pool, initial, 16)
        if verify_panel:
            for tasks, expected in zip((initial, confirmation), signatures):
                if [panels.signature(t) for t in tasks] != expected:
                    raise ValueError("WikiSQL task identities or projected row equalities changed")
    else:
        initial, confirmation = signatures
    dump(pilot / "panel.json", initial)
    dump(heldout / "panel.json", confirmation)
    dump(
        reverse / "panel.json",
        [dict(t, gold={"Y": "N", "N": "Y"}[t["gold"]]) for t in confirmation],
    )


def restore_pages(run, folder=None):
    manifest = read(ROOT / "data/panels/databench.json")
    tasks = manifest["tables"]
    if folder:
        import pyarrow.parquet as pq

        for t in tasks:
            root = folder / t["table_id"]
            for f, digest in t["sha256"].items():
                if hashlib.sha256((root / f).read_bytes()).hexdigest() != digest.lower():
                    raise ValueError(f"Unexpected upstream data at {root / f}")
            t["query"] = pq.read_table(root / "qa.parquet", columns=["question"]).to_pylist()[
                t["qa_index"]
            ]["question"]
            rows = pq.read_table(root / "sample.parquet").select(t["projection"]).to_pylist()
            for row in rows:
                for key, val in row.items():
                    if isinstance(val, float) and math.isnan(val):
                        row[key] = None
            t["rows"] = [dict(values=r) for r in rows]
            labels = {}
            codes = [
                labels.setdefault(
                    json.dumps([r[c] for c in t["projection"]], allow_nan=False), len(labels)
                )
                for r in rows
            ]
            if codes != t["classes"]:
                raise ValueError("DataBench row equivalence changed for " + t["table_id"])
    target = run / "native_tables"
    target.mkdir()
    with (target / "tasks.jsonl").open("w", encoding="utf8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=True, allow_nan=False) + "\n")
