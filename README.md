# Can a Redundant Tool Reply Change an Agent’s Later Answer?

This repository implements a paired test of whether a tool reply changes an agent's **final answer** once earlier evidence has settled the truth. It includes the task generator, prompts, model drivers, trajectory replay, table checks and unit tests for the paper.

## Run a small example

Use Python 3.9 or later. These two commands use only the standard library and work offline.

```sh
python demo.py
python -m unittest discover -s tests -v
```

The demo uses a deliberately fallible toy policy. Tool A determines the answer. The policy still requests B and C. Both branches get the same reply from C and stop with D available.

```text
After A0: certified answer N, separate probe N.
  A0 -> B0 -> C0 -> N
  A0 -> B1 -> C0 -> Y
```

The two answers disagree. Because the correct label is identical on both branches, exactly one answer is wrong. The unit tests also cover immediate answers, divergent tool paths, invalid actions, probe failures and two wrong answers.

## Choose a reproduction path

| Goal | Required inputs | Instructions |
| --- | --- | --- |
| Inspect the pairing logic | Python only | [Core method](src/paired.py) and [tests](tests/test_pairs.py) |
| Construct tasks and inspect actual prompts | WikiSQL test split | [Build from source](#build-from-source) |
| Collect new decisions | Source tables, local checkpoints and a CUDA GPU | [Inference guide](docs/inputs.md) |
| Recompute the paper's tables and replay Figure 2 | Separate companion data archive | [Offline replay](#offline-replay) and [table map](docs/results.md) |

The source repository contains no model decisions, original benchmark files or model weights. The companion data archive is a separate research artifact. The first three paths work for WikiSQL without that archive.

## Build from source

Run commands from the directory containing `reproduce.py`. The first command downloads [WikiSQL](https://github.com/salesforce/WikiSQL) from the upstream repository and verifies its digest. To use a local copy, skip the download and supply its path directly.

```sh
python fetch_inputs.py wikisql
python reproduce.py --suite build --wikisql inputs/data.tar.bz2 --out results/build
```

The [task selector](src/panels.py) constructs 160 pilot questions and 320 held-out questions from disjoint tables. A third panel reverses the verification question on those same 320 tables. Each question has five callable tools. One returns the unique matching row. The other four each have two possible nonmatching rows, giving 16 complete worlds per question.

Inspect `panel.json` and `initial_prompts.jsonl` in each of `results/build/studies/pilot`, `heldout` and `reversed_question`. Every task has one initial listed JSON prompt and seven rotations of the structured choice menu. The [inference guide](docs/inputs.md) explains how to run both interfaces and inspect the resulting pairs. Source rows and prompts remain under your chosen output directory.

## Offline replay

Extract the companion data archive in the project root. The extracted `data/`, `expected/` and `models.json` should sit beside `reproduce.py`. If you received a separate software archive, extract both archives into the same empty directory. The [data notes](docs/data.md) describe the decisions and task representations.

```sh
python demo.py --recorded
python reproduce.py
```

The first command reconstructs the recorded example in Figure 2. Full replay takes a few minutes on a CPU and requires no downloads, GPU, model weights or API credentials. Allow about 200 MB per run. Leave Python assertions enabled. Every run creates a fresh directory under `results/`. An explicit `--out` path must be empty or new.

| Command | What it verifies |
| --- | --- |
| `python reproduce.py --suite lookup` | Lookup panels, question reversal, decisions, trajectories and overlap |
| `python reproduce.py --suite main` | The above plus regeneration and comparison of the LaTeX for Tables 1–12 |
| `python reproduce.py --out results/full` | All studies, including displayed numeric values in Tables 13–35 |

A failed comparison returns a nonzero exit status. The [result guide](docs/results.md) connects each table to the replay files, identifies the denominators and explains how to trace a single pair.

## Interpret the intervention

1. Certify that all worlds compatible with the observed history agree on the answer.
2. When the policy requests another tool, change only that reply. Fix all other potential replies in both worlds.
3. Let each branch choose its own actions through termination. Track failures, immediate answers and later answers separately.
4. For the strict test, retain two valid final answers with **the same nonempty continuation**. Both branches must have called at least one more tool and observed the same later rows in the same order.

Every strict flip therefore isolates a change under matched later evidence. Eligibility depends on the policy. The analysis distinguishes world pairs from unique visible histories and source tables. Conditional flip rates alone cannot rank models or establish how often such errors occur in deployment. The [independent replay](src/lookup/validate.py) checks the histories, and the [question reversal analysis](src/lookup/compare.py) measures overlap.

## Attribution and reuse

These are controlled verification experiments adapted from [WikiSQL](https://github.com/salesforce/WikiSQL) and [DataBench Lite](https://huggingface.co/datasets/cardiffnlp/databench). Report results separately from scores on the original benchmarks. The [input guide](docs/inputs.md) includes dataset citations, model sources and usage terms.

The repository's [Apache 2.0 license](LICENSE) applies to the project code. Third-party datasets and checkpoints retain their respective terms.
