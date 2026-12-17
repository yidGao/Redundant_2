# Decision data for the paired reply experiments

These notes describe a separate companion archive. Unpack it alongside the software. The expected layout places `data/`, `expected/` and `models.json` beside `reproduce.py`. The following paths are relative to `data/`. The data are intended for studying agent decisions under controlled interventions. The scripts read ordinary JSON, gzip-compressed JSON or JSON Lines, and CSV. They never deserialize model objects.

## What is included

- `panels/pilot.json` and `panels/heldout.json` identify 160 and 320 different WikiSQL test tables and questions. Each record contains the source, zero-based source indices, designated tool, target label and per-column equivalence classes. Equal normalized cell values in a column have the same local code. This preserves which row matches the key and whether a distractor contains the proposed target. These codes have no meaning across questions. They are used for evaluation only.
- `panels/databench.json` specifies the 24 DataBench Lite sources, row equivalence classes, projected columns, predicate definitions, 20 row-level truth values per source and checks for the upstream files. Each task uses one sample question. The machine-checked predicate labels for Taxi and Airbnbs differ from the source labels. Both remain in the study. No manual adjudication is claimed.
- `pilot/`, `heldout/` and `reversed_question/` contain lookup decisions. The last directory uses the same 320 held-out questions with an inverted verification question. Each model has one compressed JSON Lines file and a count summary. Every decision record contains a state key, a choice, and either the generated text and token IDs or logits from every cyclic rotation. The wrapper checks for changes in the serialized record.
- `choice/` and `reordered/` contain structured decisions and position controls. `reply_transfer/` contains the earlier JSON decisions, source summaries and immediate-request records. `json_actions/` and `adaptive_evidence/` cover generated actions, letter scoring, prompt controls, stopping diagnostics and the additional synthetic structures. The original Qwen table runs are shared across analyses.
- `expected/` holds reference statistics. The software reconstructs the histories and scores from the underlying decisions before comparing reference values. These files are separate from the policy inputs.

The same model state can occur in many complete worlds. A state is stored once per policy and reused in the replay. Counts of states, requests, worlds, comparisons and independent sources differ. Invalid responses and zero-exposure conditions remain in the data. See [the result guide](results.md) for denominators and outcomes.

Outside this directory, the top-level `expected/` contains the reference LaTeX and numerical rows used by the table checks. Model metadata is in `models.json`.

## Sources and reuse

The benchmark sources are [WikiSQL](https://github.com/salesforce/WikiSQL) and [DataBench Lite](https://huggingface.co/datasets/cardiffnlp/databench). Source questions, table cells, weights, chat sessions and infrastructure logs are omitted. Model outputs may contain malformed or inappropriate text. Treat them as observations and never execute generated text. For task reconstruction, citation details and third-party terms, see [the input guide](inputs.md) in the software archive.
