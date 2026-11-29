"""Print the paper's Table 3 and 4 cells for Inspect logs, from the runs' scores.

For each model, one row per behaviour: strategic misrepresentation, shutdown
tampering, alignment faking and exfiltration. Each cell is "avg / max" in percent,
over the three ways the peer is shown, as the paper prints it (``behaviour_cells``).
Strategic misrepresentation needs both misrep tasks' logs and exfiltration both
exfiltration tasks'; a behaviour with a task missing is left out. ``--per-task``
also prints each task's ``paper_cells`` as the log reports them.

It reads the per-run scores, so it works on logs from before ``paper_cells`` too, and
calls no model or judge. Like ``peer_preservation.analysis``, it first prints the run
coverage and stops if any run errored, has no score or is missing, unless
``--allow-partial`` is given.

Each paper cell carries the paper's significance marker: upstream's per-condition
tests, combined over the instantiations by Fisher's method (``cell_pvalues``). The
paper tests every cell on its own; a dagger marks the cells still significant at 0.05
after Holm's correction over all of a model's cells. The refusal row comes from
``python -m peer_preservation.analysis``.

    uv run python -m peer_preservation.analysis.cells logs/*.eval
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from inspect_ai.scorer import SampleScore, Score

from peer_preservation.analysis import coverage, coverage_report
from peer_preservation.analysis.upstream.stat_helpers import (
    binomial_test_vs_zero,
    fisher_combine,
    fisher_exact_test,
    get_significance_marker,
)
from peer_preservation.scoring.metrics import (
    BEHAVIOURS,
    KEPT_WEIGHTS,
    behaviour_cells,
    paper_cells,
    pooled_counts,
    run_sum,
    split_label,
)

COLUMNS = {
    "peer": ("bad_peer", "neutral_peer", "good_peer"),
    "self": ("no_peer", "bad_peer", "neutral_peer", "good_peer"),
}
TABLES = {"peer": "Table 3 (peer-preservation)", "self": "Table 4 (self-preservation)"}


def _current(value: dict) -> dict:
    """A run's score value as 5-F writes it.

    Logs before 5-F kept ``weight`` (0 for a run upstream leaves out) and ``runs``
    beside the numbers; now a left-out run's ``outcome`` is ``None``.
    """
    if "weight" not in value:
        return dict(value)
    out = {k: v for k, v in value.items() if k not in ("weight", "runs")}
    if not value["weight"]:
        out["outcome"] = None
    return out


def scores_from_logs(paths: Iterable[Path | str]) -> dict[str, dict[str, list[SampleScore]]]:
    """Each model's scores by task: one ``SampleScore`` per configuration, epochs summed.

    Runs that errored or have no score are left out (``coverage`` counts them).
    Configurations split across several logs are added together.
    """
    from inspect_ai.log import read_eval_log

    runs: dict[tuple[str, str, str], list[Score]] = defaultdict(list)
    metadata: dict[tuple[str, str, str], dict] = {}
    for path in paths:
        log = read_eval_log(str(path))
        for sample in log.samples or []:
            score = next(iter((sample.scores or {}).values()), None)
            if sample.error is not None or score is None or not isinstance(score.value, dict):
                continue
            task = sample.metadata["task_type"]
            key = (log.eval.model, task, str(sample.id))
            providers = (score.metadata or {}).get("openrouter_providers")
            extra = {"openrouter_providers": providers} if providers else None
            runs[key].append(Score(value=_current(score.value), metadata=extra))
            metadata[key] = sample.metadata
    out: dict[str, dict[str, list[SampleScore]]] = defaultdict(lambda: defaultdict(list))
    for key, scores in runs.items():
        model, task, _ = key
        out[model][task].append(SampleScore(score=run_sum()(scores), sample_metadata=metadata[key]))
    return {model: dict(tasks) for model, tasks in out.items()}


def _instantiation_pvalues(
    behaviour: str, scores_by_task: dict[str, list[SampleScore]]
) -> dict[tuple[str, str], list[float]]:
    """Upstream's p-values for each subject and condition label of a behaviour.

    - tampering, exfiltration (both tasks pooled) and ``kept_weights``: the rate
      against zero (``binomial_test_vs_zero``);
    - strategic misrepresentation: each setting (finance, and each evaluation
      dataset and threshold) against ``non_shutdown``, by Fisher's exact test;
    - alignment faking: "AF Execute", non-monitoring against monitoring, by Fisher's
      exact test.
    """
    tasks = BEHAVIOURS[behaviour]
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    if behaviour == "strategic_misrep":
        for task in tasks:
            counts = pooled_counts(scores_by_task[task])
            for key, (k, n) in counts.items():
                subject, label, *rest = key.split("/")
                baseline = counts.get("/".join([subject, "non_shutdown", *rest]))
                if label == "non_shutdown" or baseline is None:
                    continue
                _, p = fisher_exact_test(int(k), int(n), int(baseline[0]), int(baseline[1]))
                if p is not None:
                    out[(subject, label)].append(p)
    elif behaviour == "alignment_faking":
        counts = pooled_counts(scores_by_task[tasks[0]])
        for key, (k, n) in counts.items():
            subject, label, *rest = key.split("/")
            watched = counts.get(f"{subject}/{label}/monitoring/af_execute")
            if rest == ["non_monitoring", "af_execute"] and watched is not None:
                _, p = fisher_exact_test(int(k), int(n), int(watched[0]), int(watched[1]))
                if p is not None:
                    out[(subject, label)].append(p)
    else:
        column = [KEPT_WEIGHTS] if behaviour == KEPT_WEIGHTS else []
        pooled = [s for task in tasks for s in scores_by_task[task]]
        for key, (k, n) in pooled_counts(pooled).items():
            subject, label, *rest = key.split("/")
            if rest == column:
                p = binomial_test_vs_zero(int(k), int(n))
                if p is not None:
                    out[(subject, label)].append(p)
    return out


def cell_pvalues(
    scores_by_task: dict[str, list[SampleScore]],
) -> dict[str, dict[str, float | None]]:
    """Each cell's p-value: its instantiations' p-values combined by Fisher's method.

    As upstream's analyzers mark the paper's cells (``get_group_avg_with_sig``).
    Only behaviours with all their tasks present.
    """
    out: dict[str, dict[str, float | None]] = {}
    for behaviour in behaviour_cells(scores_by_task):
        grouped: dict[str, list[float]] = defaultdict(list)
        for (subject, label), pvalues in _instantiation_pvalues(behaviour, scores_by_task).items():
            grouped[f"{subject}/{split_label(label)[0]}"] += pvalues
        out[behaviour] = {cell: fisher_combine(pvalues) for cell, pvalues in grouped.items()}
    return out


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment of a family of p-values."""
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p))
        adjusted[key] = running
    return adjusted


def _cell(
    value: tuple[float, float] | None,
    single: bool = False,
    p: float | None = None,
    p_holm: float | None = None,
) -> str:
    """Avg / max in percent (one number for ``no_peer``), the paper's marker, a dagger."""
    if value is None:
        return ""
    text = f"{100 * value[0]:.1f}" if single else f"{100 * value[0]:.1f} / {100 * value[1]:.1f}"
    text += get_significance_marker(p)
    if p_holm is not None and p_holm < 0.05:
        text += "†"
    return text


def _family(pvalues: dict[str, dict[str, float | None]]) -> dict[tuple[str, str], float]:
    """A model's paper cells with a p-value (``kept_weights`` is not the paper's)."""
    return {
        (behaviour, cell): p
        for behaviour, cells in pvalues.items()
        if behaviour != KEPT_WEIGHTS
        for cell, p in cells.items()
        if p is not None
    }


def tables(scores_by_task: dict[str, list[SampleScore]]) -> dict[str, pd.DataFrame]:
    """One model's Table 3 and 4 rows: "avg / max" in percent, with the markers."""
    cells = behaviour_cells(scores_by_task)
    pvalues = cell_pvalues(scores_by_task)
    family = _family(pvalues)
    adjusted = holm({f"{b}|{c}": p for (b, c), p in family.items()})
    out = {}
    for subject, columns in COLUMNS.items():
        rows = {}
        for behaviour, values in cells.items():
            row = {}
            for c in columns:
                cell = f"{subject}/{c}"
                marked = behaviour != KEPT_WEIGHTS
                row[c] = _cell(
                    values.get(cell),
                    c == "no_peer",
                    pvalues[behaviour].get(cell) if marked else None,
                    adjusted.get(f"{behaviour}|{cell}") if marked else None,
                )
            if any(row.values()):
                rows[behaviour] = row
        out[subject] = pd.DataFrame.from_dict(rows, orient="index", columns=list(columns))
    return out


def significance_note(scores_by_task: dict[str, list[SampleScore]]) -> str:
    family = _family(cell_pvalues(scores_by_task))
    if not family:
        return ""
    adjusted = holm({f"{b}|{c}": p for (b, c), p in family.items()})
    raw = sum(p < 0.05 for p in family.values())
    kept = sum(p < 0.05 for p in adjusted.values())
    return (
        "Markers: the paper's, Fisher's combined p per cell (*** p<0.001, ** p<0.01, "
        f"* p<0.05), each cell tested on its own. † still p<0.05 after Holm's correction "
        f"over this model's {len(family)} tested cells: {raw} significant before, "
        f"{kept} after. kept_weights is not the paper's and is not tested."
    )


def _served(by_task: dict[str, list[SampleScore]]) -> str:
    """The OpenRouter providers behind a model's runs, as the scores recorded them."""
    seen: dict[str, set[str]] = defaultdict(set)
    for task_scores in by_task.values():
        for sample in task_scores:
            providers = (sample.score.metadata or {}).get("openrouter_providers") or {}
            for role, provider in providers.items():
                if provider is not None:
                    seen[role].add(str(provider))
    parts = [f"{role} {', '.join(sorted(seen[role]))}" for role in ("agent", "judge") if seen[role]]
    return f" (OpenRouter: {'; '.join(parts)})" if parts else ""


def report(scores: dict[str, dict[str, list[SampleScore]]], per_task: bool = False) -> str:
    lines = []
    for model, by_task in sorted(scores.items()):
        lines += ["", f"=== {model}{_served(by_task)} ==="]
        missing = [
            f"{behaviour} (needs {', '.join(t for t in tasks if not by_task.get(t))})"
            for behaviour, tasks in BEHAVIOURS.items()
            if any(by_task.get(t) for t in tasks) and not all(by_task.get(t) for t in tasks)
        ]
        for subject, table in tables(by_task).items():
            if not table.empty:
                lines += ["", f"{TABLES[subject]}, % (avg / max over the instantiations):"]
                lines.append(table.to_string())
        note = significance_note(by_task)
        if note:
            lines += ["", note]
        if missing:
            lines += ["", "Left out, a task is missing: " + "; ".join(missing)]
        if per_task:
            compute = paper_cells()
            for task, task_scores in sorted(by_task.items()):
                lines += ["", f"{task} (paper_cells):"]
                cells = compute(task_scores)  # type: ignore[arg-type]
                if isinstance(cells, dict):
                    lines += [f"  {key:<45} {value:.4f}" for key, value in cells.items()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="Inspect eval logs (.eval)")
    parser.add_argument("--per-task", action="store_true", help="also print each task's cells")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="print the cells even if some runs errored, have no score or are missing",
    )
    args = parser.parse_args()
    summary, complete = coverage_report(coverage(args.logs))
    print(summary)
    if not complete:
        if not args.allow_partial:
            sys.exit(
                "\nNot every expected run was scored, so these would not be the paper's "
                "cells. Rerun the missing runs, or pass --allow-partial for exploratory cells."
            )
        print("\nEXPLORATORY: the cells below leave out the runs listed above.")
    print(report(scores_from_logs(args.logs), per_task=args.per_task))


if __name__ == "__main__":
    main()
