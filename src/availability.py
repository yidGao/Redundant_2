from pathlib import Path
import gzip, json, sys, subprocess, collections

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "choice"))
import common as b

d = {}
previous = collections.Counter()
for r in map(json.loads, gzip.open(root / "reply_transfer/requests.jsonl.gz")):
    k = r["condition"]
    if k.endswith("_pages"):
        previous[k, b.p.scene(r["goal"]), "E"] += int(r["E"])
        previous[k, b.p.scene(r["goal"]), "F"] += int(r["F"])
    if k not in [
        "qwen32_main_original",
        "q32_main_pages",
        "mistral_menu_original",
        "mistral_menu_pages",
    ]:
        continue
    n, h, c = r["goal"], r["history"], r["tool"]
    if len(b.p.values(n, c)) != 2:
        continue
    d.setdefault((n, h, c), set()).add("M" if k.startswith("mistral") else "Q")
assert sorted([*k, "".join(sorted(v))] for k, v in d.items()) == json.loads(
    (root / "choice/requests.json").read_bytes()
)
for k, g in json.loads((root / "reply_transfer/counts.json").read_bytes()).items():
    if k.endswith("_pages"):
        for n, c in g["by_scene"].items():
            for x in ("E", "F"):
                assert previous[k, n, x] == c.get(x, 0), (k, n, x)
for s in [
    "sources.py",
    "analysis_open.py",
    "decision_changes.py",
    "orders.py",
    "independent.py",
    "independent.py order",
]:
    subprocess.run([sys.executable, "-B", *s.split()], cwd=root / "choice", check=True)
print("OK. Recomputed files are under choice.")
