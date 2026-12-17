# Restoring source text and running local models

The offline analysis uses decision records and equality classes for the underlying rows. Use the original rows to inspect exact prompts or to collect new decisions. Keep the source files and any generated prompt exports local. Check the upstream terms before downloading or sharing data.

## Use the public WikiSQL source alone

Follow [the build instructions](../README.md#build-from-source) to generate the three panels. The build checks the selected task counts and writes the exact initial user prompts. To score a local model on the resulting panel, install the inference dependencies described below and run one or both commands. Use a fresh output directory each time.

```sh
python results/build/studies/heldout/scoring.py q8 /path/to/Qwen3-8B results/build-q8
python results/build/studies/heldout/scoring.py mistral /path/to/Mistral-7B-Instruct-v0.3 results/build-m7
```

Both commands generate decisions for the two interfaces and reconstruct the terminal pairs. You can evaluate the pilot or reversed questions by changing only the study directory and output path. A fresh build has no archived decisions to check against. For reference comparisons and the earlier control studies, use the separate data archive.

## Restore the original inputs for offline replay

Start in the project root with both software and data available. Only DataBench needs PyArrow. The download command contacts the original dataset hosts over HTTPS and verifies the content of each file against the recorded snapshot. It also verifies files already in place.

```sh
python -m pip install -r requirements-databench.txt
python fetch_inputs.py both
python reproduce.py --wikisql inputs/data.tar.bz2 --databench inputs/databench --out results/source
```

For a single source, use `python fetch_inputs.py wikisql` or `python fetch_inputs.py databench` and pass only the corresponding argument to `reproduce.py`. You can also point those arguments at local copies. For DataBench the supplied directory must contain one subdirectory per source, each with `qa.parquet` and `sample.parquet`. If verification fails, check the source snapshot and file integrity before proceeding.

- **WikiSQL.** [The selector](../src/panels.py) rebuilds the panel from the test split. It chooses one question per table, checks the unique matching row and assigns eight other rows in pairs to the four remaining tools. Each question has 16 worlds. The 160 pilot and 320 held-out questions use disjoint sources. The reversed question changes the verification target for the same 320 tasks.
- **DataBench Lite.** [The loader](../src/inputs.py) checks the 24 sample sources, loads the original questions and projected columns, and checks row equivalence. The task definitions, source revision, and file digests are in the companion manifest `data/panels/databench.json`. The analysis uses the executable predicates. See the [data notes](data.md) for the two disagreements with the supplied labels.

With WikiSQL restored, a full replay writes `prompts.jsonl.gz` in each of `results/source/studies/pilot`, `heldout` and `reversed_question`. Each line gives the decision key, rotation index `i`, user message and assistant prefix. The tokenizer applies its native chat template with a generation prompt and thinking disabled. The structured policy appends the prefix `{"choice":` after that template. Listed JSON uses an empty prefix. To inspect the first prompt on any platform, run the following from the project root.

```sh
python -c "import gzip,json; f=gzip.open('results/source/studies/heldout/prompts.jsonl.gz','rt',encoding='utf8'); print(json.loads(next(f))['user'])"
```

## Collect new decisions on a GPU

Use a separate Python environment with a compatible CUDA installation. The WikiSQL jobs use Qwen3-8B at revision `b968826d9c46dd6066d109eabc6255188de91218` and Mistral-7B-Instruct-v0.3 at revision `c170c708c41dac9275d15a8fff4eca08d52bab71`. The companion file `models.json` also gives a reference revision for Qwen3-32B and file identifiers for the archived Phi checkpoint. Download the weights and tokenizer under their own terms. All inference commands take a local checkpoint directory. Expose one available GPU with enough memory for the model and its batch. A BF16 model alone needs roughly two bytes per parameter, plus memory for activations and generation.

The suggested inference environment uses the PyTorch and Transformers releases recorded for the Qwen JSON study. Python 3.11 is recommended for inference. The CPU tests check the states reached by the generation drivers using archived choices. Fresh GPU runs can vary with hardware, libraries and tokenizer templates.

```sh
python -m pip install -r requirements-inference.txt
```

For a WikiSQL build without the archive, use the commands at the top of this guide after installing the dependencies. With the companion archive and both original sources, you can prepare every study as follows.

```sh
python reproduce.py --suite prepare --wikisql inputs/data.tar.bz2 --databench inputs/databench --out results/inputs
python results/inputs/studies/heldout/scoring.py q8 /path/to/Qwen3-8B results/new-q8
python results/inputs/studies/heldout/scoring.py mistral /path/to/Mistral-7B-Instruct-v0.3 results/new-m7
```

The preparation command above also needs the DataBench dependency from the first section. For lookup alone, omit `--databench inputs/databench`. Each output path must be new. Each lookup run saves `<output>/<job>/decisions.jsonl`, aggregate results under `<output>/statistics/wiki.json` and per-world and per-pair files where applicable. Compare these with the matching archived policy in `studies/heldout/statistics/verified.json` from a full replay. Replace `heldout` in the command with `pilot` or `reversed_question` for the other panels.

Lookup scoring uses BF16, scaled dot-product attention, seed 42 and batches of up to 44. Listed JSON uses greedy decoding for up to 24 new tokens. Structured choice rotates each action through every position and selects the highest average next-token logit. An exact tie is a failure. [The scoring driver](../src/lookup/scoring.py) also supports a CPU-only `check` job in the prepared study directories. It verifies the set of decision states reached under the archived policy.

### Other studies

The following paths are relative to `results/inputs/studies/`. Supply a model directory and a fresh output directory after each scoring job. The first three studies require restored DataBench inputs.

| Driver | Jobs | Output |
| --- | --- | --- |
| `choice/scoring.py` | `q8`, `mistral` | Structured actions on matched and autonomous histories |
| `reordered/scoring.py` | `q8`, `mistral` | Structured actions after page reassignment |
| `reply_transfer/scoring.py` | `q8`, `q32`, `phi`, `mistral`, `q8_menu`, `mistral_menu`, `phi_menu` | Generated actions for the earlier reply experiments |

The last two drivers take a new gzip output **file**. The letter policy accepts `qwen8`, `qwen32` or `mistral` and the optional `--prefill` control. The JSON policy accepts `qwen8` or `qwen32`. Run these examples from the project root.

```sh
python results/inputs/studies/adaptive_evidence/predict.py qwen8 /path/to/Qwen3-8B results/fresh-letters.jsonl.gz
python results/inputs/studies/json_actions/predict.py qwen32 /path/to/Qwen3-32B results/fresh-json.jsonl.gz
```

New outputs stay separate from the reference decisions. The full offline replay always checks the archived decisions against the published counts.

## Sources and credit

- [Zhong, Xiong and Socher, 2017](https://arxiv.org/abs/1709.00103) introduced WikiSQL. The [upstream repository](https://github.com/salesforce/WikiSQL) carries the BSD 3-Clause license. Respect the terms of the underlying tables.
- [Osés Grijalba et al., 2024](https://aclanthology.org/2024.lrec-main.1179/) introduced DataBench. The [dataset card](https://huggingface.co/datasets/cardiffnlp/databench) lists MIT terms. Check the original sources for any additional terms.
- See the model cards for [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B), [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) and [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct). The archived Phi checkpoint came from the LLM-Research mirror.
