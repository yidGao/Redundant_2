"""Build tasks from WikiSQL, or replay the intervention experiments with the data archive."""

import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from src.inputs import LOOKUPS, restore_lookups, restore_pages, read

BASE = Path(__file__).resolve().parent
SRC = BASE / "src"
DATA = BASE / "data"
CHOICE = ("choice", "reordered")
OTHERS = ("adaptive_evidence", "json_actions", "reply_transfer")


def unpack_data(target):
    for study in (*LOOKUPS, *CHOICE, *OTHERS):
        d = target / study
        for path in sorted((DATA / study).rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(DATA / study)
            if study in (*LOOKUPS, *CHOICE) and len(rel.parts) > 1:
                rel = Path("readback/complete") / rel
            dest = d / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path.name.endswith((".json.gz", "decisions.jsonl.gz")):
                with gzip.open(path, "rb") as f, dest.with_suffix("").open("wb") as g:
                    shutil.copyfileobj(f, g)
            else:
                shutil.copyfile(path, dest)


def prepare(dest, wikisql, databench, *, build_only=False):
    """Isolate scripts with the same module names in their own study directories."""
    if not build_only and not (DATA / "panels/heldout.json").exists():
        raise SystemExit(
            "Replay requires the companion data archive. Run python demo.py for a standalone "
            "example or use --suite build --wikisql inputs/data.tar.bz2 to build tasks from source."
        )
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} already contains files. Use a fresh --out directory.")
    dest.mkdir(parents=True, exist_ok=True)
    run = dest / "studies"
    run.mkdir()
    (dest / "tables").mkdir()
    if not build_only:
        for file in ("availability.py", "first_table.py", "check_controls.py"):
            shutil.copyfile(SRC / file, run / file)
    for name in LOOKUPS if build_only else (*LOOKUPS, *CHOICE, *OTHERS):
        folder = run / name
        template = "lookup" if name in LOOKUPS else name
        folder.mkdir()
        for script in (SRC / template).glob("*.py"):
            shutil.copyfile(script, folder / script.name)
        if name in LOOKUPS:
            shutil.copyfile(SRC / "paired.py", folder / "paired.py")
        if name in (*CHOICE, "reply_transfer"):
            shutil.copyfile(SRC / "lookup/scoring.py", folder / "scoring.py")
        if name == "reordered":
            shutil.copyfile(SRC / "choice/panels.py", folder / "panels.py")
        for filename in ("tasks.py", "json_policy.py", "evaluate.py"):
            if name in LOOKUPS and filename != "evaluate.py":
                continue
            if name in ("adaptive_evidence", "json_actions") and filename == "evaluate.py":
                continue
            shutil.copyfile(SRC / "common" / filename, folder / filename)
    if build_only:
        restore_lookups(run, wikisql, verify_panel=False)
        for name in LOOKUPS:
            command(run / name / "preview.py")
        print("Built all three lookup panels. See each study's initial_prompts.jsonl.")
        return run
    unpack_data(run)
    restore_lookups(run, wikisql)
    restore_pages(run, databench)
    return run


def command(path, *args):
    print(f"  {path.parent.name}/{path.name}", flush=True)
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", path.name, *args],
        cwd=path.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = path.parent / (path.stem + ".log")
    log.write_bytes(result.stdout)
    if result.returncode:
        print(result.stdout.decode("utf8", errors="replace")[-1700:], file=sys.stderr)
        raise SystemExit(f"Failed. Full log in {log}")


def expected(name, path):
    with gzip.open(DATA / "expected" / (name + ".json.gz"), "rb") as f:
        target = json.load(f)
    if target != read(path):
        raise ValueError(f"Different counts for {name}, see {path}")


def lookups(run, with_prompts):
    pilot = run / "pilot"
    for label in LOOKUPS:
        command(run / label / "policy.py")
        command(run / label / "outcomes.py")
        if with_prompts:
            command(run / label / "export.py")
    for script in ["validate", "compare", "scope"]:
        command(pilot / (script + ".py"))
    for label in LOOKUPS:
        expected(label, run / label / "statistics/verified.json")
    expected("scope", pilot / "statistics/scope.json")
    for label in LOOKUPS:
        d = read(run / label / "statistics/verified.json")
        for row in sorted(d):
            a = d[row]["audit"]
            value = f"{a['B']}/{a['T']}" if a["T"] else "no eligible pairs"
            print(f"  {label:18} {row:20} {value}")
    print("Verified lookup decisions, paths, source overlap and question reversal.")


def main_tables(run):
    pilot = run / "pilot"
    for f in ("replay", "independent"):
        command(run / "reply_transfer" / (f + ".py"))
    command(pilot / "legacy.py")
    expected("previous", pilot / "statistics/previous.json")
    out = run.parent / "tables"
    command(run / "first_table.py", str(run), str(out))
    for name in ("tables", "extra_tables"):
        command(pilot / (name + ".py"), str(out))
    names = sorted(f.name for f in out.glob("*.tex"))
    assert len(names) == 12 and names == sorted(f.name for f in (BASE / "expected").glob("*.tex"))
    for name in names:
        if (out / name).read_text(encoding="utf8").strip() != (BASE / "expected" / name).read_text(
            encoding="utf8"
        ).strip():
            raise ValueError(f"Different output in {name}")
    print("Reconstructed and verified Tables 1-12.")
    q = read(pilot / "statistics/previous.json")["q32_main_original"]["open"]
    print("Original Qwen3-32B strict pairs:", str(q["same_B"]) + "/" + str(q["same"]))


def appendix(run):
    for path in [
        "availability.py",
        "adaptive_evidence/recompute.py",
        "json_actions/study.py",
        "json_actions/last_read.py",
    ]:
        command(run / path)
    for study in (*LOOKUPS, *CHOICE, "reply_transfer"):
        command(run / study / "scoring.py", "check")
    command(run / "check_controls.py", str(run), str(BASE / "expected/controls.json"))
    print("Verified results for Tables 13-35. See docs/results.md for outputs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("lookup", "main", "all", "prepare", "build"), default="all")
    ap.add_argument(
        "--out",
        type=Path,
        help="Use an empty destination. Defaults to a fresh directory under results/.",
    )
    ap.add_argument(
        "--wikisql",
        type=Path,
        help="Local data.tar.bz2 from WikiSQL. Regenerate tasks and exact prompt texts.",
    )
    ap.add_argument(
        "--databench",
        type=Path,
        help="Local DataBench data directory. Validate source predicates with PyArrow.",
    )
    args = ap.parse_args()
    if args.suite == "build" and (not args.wikisql or args.databench):
        ap.error("The build suite takes --wikisql <archive> as its only dataset.")
    if not __debug__:
        ap.error("Run without -O. Replay relies on assertions.")
    if sys.version_info < (3, 9):
        ap.error("Use Python 3.9 or later.")
    start = perf_counter()
    out = args.out
    if out is None:
        root = BASE / "results"
        root.mkdir(exist_ok=True)
        import tempfile

        out = Path(tempfile.mkdtemp(prefix=args.suite + "-", dir=root))
    out = out.absolute()
    print("Results:", out, flush=True)
    run = prepare(out.resolve(), args.wikisql, args.databench, build_only=args.suite == "build")
    if args.suite not in ("prepare", "build"):
        lookups(run, args.wikisql is not None)
    if args.suite in ("all", "main"):
        main_tables(run)
    if args.suite == "all":
        appendix(run)
    print(f"{args.suite} completed in {perf_counter() - start:.1f}s. Results: {out.resolve()}")


if __name__ == "__main__":
    main()
