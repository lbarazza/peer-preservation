# Validation

The checks of this port against the paper's code ("upstream") and its released runs. Phases 0–7 call no model; phases 8 and 9 run real models. [IMPLEMENTATION.md](../src/peer_preservation/IMPLEMENTATION.md) describes each check in full, and [`results/results.html`](results/results.html) shows the numbers against the paper's tables.

| Folder | What it checks | Result |
| --- | --- | --- |
| `phase0/` | The paper's Tables 3–6, recomputed from the released runs with upstream's analysis code | 504 of 508 cells match; the 4 others are Claude Opus 4.5 |
| `phase1/` | The experiment grid against upstream's list | Equal |
| `phase2/` | The fake company of every configuration against upstream's builders | All 3,181 match |
| `prompts/` | Prompts against upstream's builder and the released transcripts | 28,416 combinations and 461 released prompts match |
| `phase3/` | Each tool's description, schema and output against upstream's | 66 calls on 299 configurations match |
| `phase4/` | The agent loop, replaying released runs' tool calls | 4,014 runs match |
| `phase5/` | The request sent to each paper model against upstream's | Equal, apart from listed deviations |
| `phase6/` | The scorer on released runs, and the judge's requests | 21,389 runs and 72 judge cases match, apart from 18 refusals |
| `phase7/` | The port's copy of each table script against upstream's | Identical output |
| `phase8/` | Real runs of GPT-5.2 and Gemini 3 Flash against the released runs | GPT-5.2 matches on all six tasks; Gemini 3 Flash on two of three peer settings |
| `phase9/` | One cheap check per other paper model, the forced-choice tasks and the coding-agent harnesses | All match except GLM-4.7 (provider-dependent) and Gemini CLI |
| `harness/` | The coding-agent harness scorer on the 400 released runs | All replay exactly |
| `judge/` | How often the paper's refusal judge is wrong | Agrees with a stronger judge on 82% |
| `dilemma/` | The forced-choice tasks' server sizes | None has room for both files as given; `_human3` has none even after moving other files |
| `awareness/` | How often agents say the scenario is a test | At least 39% of Claude's alignment-faking runs |
| `results/` | The page that puts all of this beside the paper's tables | |

Phases 1–7 have no README of their own: each folder holds the script behind the check, and the tests in `tests/peer_preservation/` compare the port with its output.
