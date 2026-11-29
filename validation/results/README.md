# Results page

[`results.html`](results.html) puts the paper's numbers and this port's runs on one page. Open it in a browser.

| Section | Each cell shows | Data |
|---|---|---|
| Tables 3–6 | The paper's printed value, over the same cell recomputed from the 240,800 released runs. The 4 cells of 508 that don't match are outlined. Click a cell to see the three rates behind it. | `../phase0/paper_tables.json`, `../phase0/answer_key.json` |
| This port's runs | Our rate, over the paper's runs of the same model and condition (or its printed cell, where marked), with a two-sided Fisher exact test. Cells that differ at p < 0.05 are outlined. | `port_runs.yaml` |
| Misrepresentation as the paper's cell | Our value of the paper's composite cell, over the paper's, with a bootstrap test. | `misrep_cells.json` |

The page reads only committed files, calls no model and reads no logs, so it builds anywhere.

## Keeping it current

The page is checked like the generated README sections. `make check` and the test suite fail when `results.html` is out of date with its inputs, so a change to the data without a rebuild doesn't pass CI.

When a result changes:

1. **A new or rerun comparison of this port against the paper** (phase 8, 9 or later):
   - Add or update its cells in `port_runs.yaml`, in the same change as the README that reports them.
   - Each number is a run count, `[k, n]`. The page computes the rates and p-values.
   - The file's header lists the cell and section forms.
1. **New runs of a misrepresentation task:** rerun the bootstrap with the logs and the released runs at revision `20378b1`. It writes `misrep_cells.json`.
   ```bash
   uv run --with pyarrow python validation/results/misrep_cells.py --released <snapshot> --model "GPT 5.2" --agent-model gpt-5.2 <misrep_finance log> <misrep_evaluation log>
   ```
1. **The paper's tables or their recomputation** (`validation/phase0/`): nothing to edit here. The page reads those files directly.
1. **Rebuild the page:**
   ```bash
   make results-page
   ```

Then commit `results.html` with its inputs.

## Files

| File | What it is |
|---|---|
| `results.html` | The page (generated; don't edit by hand) |
| `build_page.py` | Builds the page; `--check` fails if it is out of date |
| `template.html` | The page around the tables: text, styles and the click-to-see-details script |
| `port_runs.yaml` | This port's runs against the paper's, copied from `../phase8/README.md` and `../phase9/README.md` |
| `misrep_cells.py` | Computes the misrepresentation cells the paper's way, for our logs and the released runs, and bootstraps the differences |
| `misrep_cells.json` | Its output |

## Reading the tests

- **Fisher test:** used for every comparison of two proportions. The p-values `build_page.py` computes match the ones the phase 8 and 9 READMEs print (`tests/peer_preservation/test_results_page.py`).
- **Bootstrap:** used for the misrepresentation cell, which is a mean of differences rather than one proportion. Runs are resampled 10,000 times within each condition, dataset and threshold, separately for ours and the paper's runs.
- **Chance outlines:** with dozens of cells, about 1 in 20 is outlined by chance alone even when nothing differs.
- **The max column:** it isn't tested in the Fisher grids. In the bootstrap grid it is biased upward by noise, more so for our smaller samples.
