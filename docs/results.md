# Reading the replay

Full replay requires the companion data archive. A run creates a directory with `studies/` and `tables/`. The paths below are relative to that directory. Each study gets its own copy of the task and policy modules. This keeps identical module names and per-study decisions separate. Every command writes its log beside its working copy. Reference values under `expected/` and `data/expected/` are read only for checks.

## Trace one result

1. Run `python reproduce.py --suite main --out results/main` from the project root.
2. Open `results/main/studies/pilot/statistics/q8_json_pairs.csv`. Filter for task `w07963`, request `A0B`, and both later histories equal to `C0`.
3. Compare `r0` and `r1`. The row has truth N, probe N, two later calls to C across the branches, and opposite final answers. The four possible assignments to the two unseen rows give four rows in this file.
4. Open `results/main/studies/heldout/statistics/q8_json_pairs.csv`. Keep rows with `k > 0`, `V = 1`, `C = 1` and `same = 1`. Sum the `B` column to count disagreements. To collapse identical visible comparisons, keep one row per `(n, request, s0, s1)` before summing.

## From requests to terminal pairs

| Field | Definition |
| --- | --- |
| `n`, `source`, `family` | Task ID, source table or scenario, and task structure |
| `world0` | First assignment in tool order. The paired world changes the intervened tool's digit from 0 to 1. |
| `request`, `read` | Common history followed by the selected tool, and that tool alone. In `A0B`, A has returned option 0 and the agent now requests B. |
| `first`, `truth`, `probe` | Shortest certified history, common label, and separate answer readout. The policy never sees the probe. |
| `k`, `variable` | Number of callable tools left after the intervention and number with two distinct remaining alternatives |
| `u0`, `u1` | Next actions after the two replies. They can be answers, reads or failed actions. |
| `s0`, `s1` | Entire later tool histories, excluding the changed reply and the final label |
| `r0`, `r1` | Final answers or failure codes |
| `E`, `F` | Both next actions are valid answers, and those answers disagree, respectively |
| `V`, `B` | Both final answers are valid, and those answers disagree, respectively |
| `C`, `same` | Both branches read further, and both later sequences match, respectively. Two empty sequences also match. Require both flags for the strict test. |
| `open_end`, `at_first` | Both branches finish with a tool left, and the intervened request occurs at first sufficiency, respectively |

The strict denominator M counts valid pairs with a common nonempty continuation. J counts the disagreements in M. In the aggregate JSON, `open.same` is M and `open.same_B` is J. In the lookup audit these are `audit.T` and `audit.B`. Lowercase `open` in the aggregate refers to tools available just after the intervention. The CSV flag `open_end` refers to tools still available at termination.

The earlier request analysis in Table 1 uses C for the number of eligible requests with a correct initial probe and L for the number that flip. These are different from the per-pair CSV flag C. Table 1 deduplicates on observed requests. Worlds that differ only in unseen rows contribute separately to the latter count.

An invalid terminal action stays in the opportunity count N. It supplies no pair of Boolean labels. If the probe alone fails, the final answers remain usable for B/V. For a valid probe and two valid endpoints, the earlier readout is credited twice. A lost endpoint changes from a correct probe to a wrong final answer. A gained endpoint changes in the other direction. The assignment order of replies 0 and 1 carries no treatment direction.

## Table map

Tables 1–12 are regenerated and compared with the reference LaTeX. For Tables 13–35 the control scripts recalculate the results and check displayed numeric cells against the companion reference file `expected/controls.json`. The latter check covers values and rounding, not page layout. Each policy also has separate checks for the decisions used to construct the aggregates.

| Tables | Scope | Where to inspect the results |
| --- | --- | --- |
| 1 | Immediate responses after a correct probe | `studies/reply_transfer/replay.log`, `requests.jsonl.gz`, `tables/table_transfer_harm.tex` |
| 2 and 12 | Retrospective terminal interventions | `studies/pilot/statistics/previous.json` and files such as `q32_main_original_pairs.csv` |
| 3–4 | Lookup coverage, flips and accuracy transitions | `studies/heldout/statistics/verified.json` and `*_worlds.csv`, `*_pairs.csv`, `*_sources.csv` |
| 5 | Correct versus wrong wording | `studies/reversed_question/statistics/verified.json` and its `overlap` entries |
| 6–11 | Failure counts, paths, source sensitivity, condition count and termination | `studies/{pilot,heldout,reversed_question}/statistics/verified.json` and `studies/pilot/statistics/scope.json` |
| 13–19 | Common histories, native decisions and tool reassignment | `studies/choice/*_analysis.json`, `action_changes.csv`, `orders.csv` and `*_order_pairs.csv` |
| 20–27 and 29 | Original tasks, DataBench pages, intact samples, quotas, action menus and answer probes | `studies/reply_transfer/counts.json`, `scenes.csv`, `shared.json`, `replay.log` and `independent.log` |
| 28 | Deleting one source at a time or both dominant sources | `studies/choice/source_deletions.csv` |
| 30–34 | Action format, instructions, early answers and additional synthetic tasks | `studies/adaptive_evidence/recompute.log`, `studies/json_actions/study.log` and each model's checked `summary.json` |
| 35 | Last-reply controls | `studies/json_actions/last_read.log` and `last_read.json` |

Rows with no eligible comparison are retained. A missing per-pair CSV can mean the policy never requested a redundant read. Check the matching world file and the opportunity counts before interpreting an empty denominator. Earlier studies use `H` for the count called L in the paper, and `balanced` for the structured choice interface.

## Scope and limitations

The original interventions and extensions on earlier traces are retrospective. Selection for the first 160 WikiSQL tables preceded generation. The strict endpoint was chosen after this pilot and before evaluation on 320 disjoint tables. Reversing the question reuses those same 320 tables. This sequence was fixed locally and has no public preregistration. No pair is treated as an independent task when reporting the number of sources.

The release audits deterministic decisions with finite tools and a trusted predicate. The matching condition selects paths after the intervention. All frequencies condition on observed opportunities, and the stopping probe changes the instruction. A disagreement guarantees an error on one branch but gives no general recommendation to cut every search short.
