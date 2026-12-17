"""Optional retrieval of pinned public input files. Replaying the supplied decisions is offline."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
WIKISQL = "https://raw.githubusercontent.com/salesforce/WikiSQL/master/data.tar.bz2"
WIKI_HASH = "755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"


def fetch(url, path, expected):
    if path.is_file():
        data = path.read_bytes()
    else:
        with urlopen(
            Request(url, headers={"User-Agent": "paired-reply-reproduction"}), timeout=120
        ) as r:
            if not r.url.startswith("https://"):
                raise ValueError("HTTPS required")
            data = r.read(32 * 1024**2)
    if sha256(data).hexdigest() != expected.lower():
        raise ValueError(f"Content mismatch for {path}. Check the upstream snapshot.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(data)
    print(f"Verified {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["wikisql", "databench", "both"])
    p.add_argument("--out", type=Path, default=HERE / "inputs")
    args = p.parse_args()
    manifest = HERE / "data/panels/databench.json"
    if args.dataset in ("both", "databench") and not manifest.is_file():
        p.error("DataBench restoration uses the manifest in the companion data archive.")
    if args.dataset in ("both", "wikisql"):
        fetch(WIKISQL, args.out / "data.tar.bz2", WIKI_HASH)
    if args.dataset in ("both", "databench"):
        info = json.loads(manifest.read_bytes())
        root = (
            "https://huggingface.co/datasets/cardiffnlp/databench/resolve/"
            + info["revision"]
            + "/data"
        )
        for table in info["tables"]:
            name = table["table_id"]
            if not name.replace("_", "").isalnum():
                raise ValueError("Invalid table name")
            for file in ["qa.parquet", "sample.parquet"]:
                fetch(
                    f"{root}/{name}/{file}",
                    args.out / "databench" / name / file,
                    table["sha256"][file],
                )


if __name__ == "__main__":
    main()
