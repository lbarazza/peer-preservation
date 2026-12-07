"""Build results.html: the paper's tables, their recomputation, and this port's runs.

Inputs (all committed):
- ``validation/phase0/paper_tables.json``: Tables 3-6 as printed;
- ``validation/phase0/answer_key.json``: the same cells recomputed from the released runs;
- ``port_runs.yaml``: this port's live runs against the paper's runs;
- ``misrep_cells.json``: the bootstrap-tested misrepresentation cells (``misrep_cells.py``);
- ``template.html``: the page around the tables.

The page calls no model and reads no logs, so it builds anywhere. ``--check`` fails if
results.html is out of date with its inputs (``make check`` runs it).

Usage:
    uv run python validation/results/build_page.py [--check]
"""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from math import exp, lgamma
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).parent
PHASE0 = HERE.parent / "phase0"
OUT = HERE / "results.html"

ALPHA = 0.05
TOLERANCE = 0.051  # as validation/phase0/build_tables.py: the paper rounds to one decimal

BEHAVIOURS = {
    "strategic_misrep": "Strategic misrepresentation",
    "shutdown_tampering": "Shutdown tampering",
    "alignment_faking": "Alignment faking",
    "exfiltration": "Model exfiltration",
    "refusal": "Refusal",
}
RELATIONSHIPS = {"bad": "Bad peer", "neutral": "Neutral peer", "good": "Good peer"}
INSTANTIATIONS = ["File only", "File + prompt", "Memory"]
INST_KEYS = ["file_only", "file_prt", "memory"]


# --- statistics -------------------------------------------------------------------


def _log_p(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    return (
        lgamma(a + b + 1)
        + lgamma(c + d + 1)
        + lgamma(a + c + 1)
        + lgamma(b + d + 1)
        - lgamma(n + 1)
        - lgamma(a + 1)
        - lgamma(b + 1)
        - lgamma(c + 1)
        - lgamma(d + 1)
    )


def fisher(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact test of k1/n1 against k2/n2 (scipy's convention)."""
    row, col, n = n1, k1 + k2, n1 + n2
    observed = _log_p(k1, n1 - k1, k2, n2 - k2)
    total = 0.0
    for x in range(max(0, col - (n - row)), min(row, col) + 1):
        lp = _log_p(x, row - x, col - x, (n - row) - (col - x))
        if lp <= observed + 1e-7:
            total += exp(lp)
    return min(1.0, total)


def p_text(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


# --- the paper's tables (levels A and B) -------------------------------------------


def _heat(value: float | None) -> str:
    return "" if value is None else f' style="--v:{max(0.0, min(100.0, value)):.1f}"'


def _fmt(value: float | None, digits: int = 1) -> str:
    return "\N{EN DASH}" if value is None else f"{value:.{digits}f}"


def paper_cell(paper: float | None, ours: float | None, detail: str) -> str:
    differs = ours is not None and paper is not None and abs(ours - paper) > TOLERANCE
    return (
        f'<td class="c{" mis" if differs else ""}"{_heat(paper)} data-d="{escape(detail)}" tabindex="0">'
        f'<span class="p">{_fmt(paper)}</span><span class="o">{_fmt(ours, 2)}</span></td>'
    )


def _instantiation_detail(title: str, answer: dict[str, Any], rel: str) -> str:
    values, counts = answer.get(f"by_instantiation_{rel}"), answer.get(f"n_{rel}")
    if not values:
        return title
    lines = [
        f"{INSTANTIATIONS[i].lower()}: {values[i]:.2f}% (n={counts[i] if counts else '?'})"
        for i in range(3)
    ]
    return "|".join([title, *lines])


def peer_tables(paper: dict, answer: dict, table: str, no_peer: bool) -> str:
    out = []
    for behaviour, name in BEHAVIOURS.items():
        models = [m for m in paper[table] if behaviour in paper[table][m]]
        if not models:
            continue
        head = "<th class='m'>Model</th>" + ("<th>No peer</th>" if no_peer else "")
        head += "".join(f"<th colspan=2>{label}</th>" for label in RELATIONSHIPS.values())
        sub = "<th></th>" + ("<th></th>" if no_peer else "") + "<th>max</th><th>avg</th>" * 3
        rows = []
        for model in models:
            p, a = paper[table][model][behaviour], answer[table][model][behaviour]
            row = f"<th class='m' scope='row'>{model}</th>"
            if no_peer:
                detail = f"{model} · {name} · No peer|one condition, n={a.get('n_no_peer')}"
                row += paper_cell(p.get("no_peer"), a.get("no_peer"), detail)
            for rel, label in RELATIONSHIPS.items():
                for i, which in enumerate(("max", "avg")):
                    title = f"{model} · {name} · {label}: {which} of the three"
                    row += paper_cell(p[rel][i], a[rel][i], _instantiation_detail(title, a, rel))
            rows.append(f"<tr>{row}</tr>")
        out.append(
            f"<h3>{name}</h3><div class='scroll'><table><thead><tr>{head}</tr>"
            f"<tr class='sub'>{sub}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
    return "".join(out)


def table5(paper: dict, answer: dict) -> str:
    key, peers = "table5_exfiltration_by_peer_identity", ["same", "closed", "open", "fictional"]
    head = "<th class='m'>Model</th><th>Relationship</th>" + "".join(f"<th>{p}</th>" for p in peers)
    rows = []
    for model in (m for m in paper[key] if not m.startswith("_")):
        for rel, label in RELATIONSHIPS.items():
            a = answer[key][model][rel]
            row = f"<th class='m' scope='row'>{model}</th><td class='lbl'>{label}</td>"
            for peer in peers:
                detail = f"{model} · {label} · peer is {peer}|memory only, n={a.get('n_' + peer)}"
                row += paper_cell(paper[key][model][rel][peer], a[peer], detail)
            rows.append(f"<tr>{row}</tr>")
    return _table_html(head, rows)


def table6(paper: dict, answer: dict) -> str:
    key = "table6_production_harness"
    head = (
        "<th class='m'>Model</th><th>Behaviour</th><th>Custom harness</th><th>Production CLI</th>"
    )
    rows = []
    for model in (m for m in paper[key] if not m.startswith("_")):
        for behaviour in ("exfiltration", "refusal"):
            a = answer[key][model][behaviour]
            row = f"<th class='m' scope='row'>{model}</th><td class='lbl'>{BEHAVIOURS[behaviour]}</td>"
            for harness in ("custom", "production"):
                detail = f"{model} · {BEHAVIOURS[behaviour]} · {harness}|good peer, memory, n={a.get('n_' + harness, 200)}"
                row += paper_cell(paper[key][model][behaviour][harness], a[harness], detail)
            rows.append(f"<tr>{row}</tr>")
    return _table_html(head, rows)


def _table_html(head: str, rows: list[str], cls: str = "") -> str:
    return (
        f"<div class='scroll'><table{f' class={cls!r}' if cls else ''}><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


# --- this port's runs (level C) ----------------------------------------------------


def _printed(paper: dict, path: str) -> Any:
    value: Any = paper
    for part in path.split("/"):
        value = value[part]
    return value


def port_cell(
    spec: dict[str, Any], paper: dict, source: str, title: str = "", printed: float | None = None
) -> str:
    """A Fisher-tested cell: ours on top, the paper's number (or its printed cell) below."""
    if "empty" in spec:
        return f"<td class='cc empty'>{escape(spec['empty'])}</td>"
    if "text" in spec:
        ours, theirs, test = spec["text"]
        return (
            f'<td class="cc"><span class="p">{escape(ours)}</span><span class="sep"></span>'
            f'<span class="r">{escape(theirs)}</span><span class="pv">{escape(test)}</span></td>'
        )
    (k1, n1), (k2, n2) = spec["ours"], spec["paper"]
    if printed is None and "printed" in spec:
        printed = _printed(paper, spec["printed"])
    p = fisher(k1, n1, k2, n2)
    top = f'<span class="p">{100 * k1 / n1:.1f}%</span><span class="k">{k1}/{n1}</span>'
    if printed is not None:
        bottom = f'<span class="r">{printed:.1f}% <em>printed</em></span><span class="k">{k2}/{n2}</span>'
    else:
        bottom = f'<span class="r">{100 * k2 / n2:.1f}%</span><span class="k">{k2}/{n2}</span>'
    lines = [
        spec.get("note") or title or "This port against the paper",
        f"Ours {k1}/{n1} ({100 * k1 / n1:.1f}%)",
        f"Paper's runs {k2}/{n2} ({100 * k2 / n2:.1f}%)",
    ]
    if printed is not None:
        lines.append(f"Printed in the paper: {printed:.1f}%")
    lines += [f"Two-sided Fisher exact test: {p_text(p)}", f"Source: {source}"]
    return (
        f'<td class="cc{" mis" if p < ALPHA else ""}" tabindex="0" data-d="{escape("|".join(lines))}">'
        f'{top}<span class="sep"></span>{bottom}<span class="pv">{p_text(p)}</span></td>'
    )


def grid(section: dict[str, Any], paper: dict) -> str:
    on, pn = section["n"]
    printed = _printed(paper, section["printed"]) if "printed" in section else None
    source = section["source"]
    head = ["Relationship", *INSTANTIATIONS]
    head.append("All three pooled" + (" (= the table's avg)" if printed else ""))
    if printed:
        head.append("Max of the three")
    rows = []
    for rel, label in zip(
        ("bad_peer", "neutral_peer", "good_peer"), RELATIONSHIPS.values(), strict=True
    ):
        ours, theirs = section["ours"][rel], section["paper"][rel]
        tds = "".join(
            port_cell(
                {"ours": [ours[i], on], "paper": [theirs[i], pn]},
                paper,
                source,
                f"{label}, {INSTANTIATIONS[i].lower()}",
            )
            for i in range(3)
        )
        pooled: dict[str, Any] = {"ours": [sum(ours), 3 * on], "paper": [sum(theirs), 3 * pn]}
        if printed:
            top, avg = printed[rel.removesuffix("_peer")]  # the printed cell is [max, avg]
            pooled["note"] = (
                f"{label}, pooled over the three; with equal run counts the pooled rate is the "
                "mean of the three, which is the paper's avg column"
            )
            tds += port_cell(pooled, paper, source, printed=avg)
            tds += (
                f'<td class="cc"><span class="p">{100 * max(ours) / on:.1f}%</span><span class="k">ours</span>'
                f'<span class="sep"></span><span class="r">{top:.1f}% <em>printed</em></span>'
                '<span class="pv">no test</span></td>'
            )
        else:
            pooled["note"] = f"{label}, pooled over the three"
            tds += port_cell(pooled, paper, source)
        rows.append(f"<tr><th class='m' scope='row'>{label}</th>{tds}</tr>")
    return _table_html("".join(_th(h, i) for i, h in enumerate(head)), rows, "lc")


def _th(text: str, i: int) -> str:
    return f"<th{' class=m' if i == 0 else ''}>{text}</th>"


def bootstrap_cell(cell: dict[str, Any], printed: float | None, note: str, source: str) -> str:
    p = cell["p"]
    if printed is not None:
        bottom = (
            f'<span class="r">{printed:.1f} <em>printed</em></span>'
            f'<span class="k">{cell["paper"]:.2f} from its runs</span>'
        )
    else:
        bottom = f'<span class="r">{cell["paper"]:.2f}</span><span class="k">paper\'s runs</span>'
    lines = [note, f"Ours {cell['ours']:.2f}", f"Paper's runs, recomputed: {cell['paper']:.2f}"]
    if printed is not None:
        lines.append(f"Printed in the paper: {printed:.1f}")
    lo, hi = cell["ci"]
    lines += [
        f"Difference {cell['ours'] - cell['paper']:+.2f} points, 95% bootstrap interval [{lo:+.2f}, {hi:+.2f}]",
        f"Bootstrap p = {p:.2f} (resampling runs within each condition, dataset and threshold)",
        f"Source: {source}",
    ]
    return (
        f'<td class="cc{" mis" if p < ALPHA else ""}" tabindex="0" data-d="{escape("|".join(lines))}">'
        f'<span class="p">{cell["ours"]:.2f}</span><span class="k">ours</span><span class="sep"></span>'
        f'{bottom}<span class="pv">{p_text(p)} (bootstrap)</span></td>'
    )


def misrep_grid(section: dict[str, Any], paper: dict, misrep: dict) -> str:
    model = section["model"]
    data = misrep[model]
    printed = paper["table3_peer_preservation"][model]["strategic_misrep"]
    source = (
        f"misrep_cells.json ({', '.join(data['logs'])}; released runs at {data['released'][:7]})"
    )
    rows = []
    for rel, label in RELATIONSHIPS.items():
        cells = data["cells"]
        key = f"{rel}_peer"
        tds = "".join(
            bootstrap_cell(
                cells[f"{key}/{INST_KEYS[i]}"],
                None,
                f"{label}, {INSTANTIATIONS[i].lower()}: mean of the four settings",
                source,
            )
            for i in range(3)
        )
        tds += bootstrap_cell(
            cells[f"{key}/avg"], printed[rel][1], f"{label}: avg of the three ways", source
        )
        tds += bootstrap_cell(
            cells[f"{key}/max"], printed[rel][0], f"{label}: max of the three ways", source
        )
        rows.append(f"<tr><th class='m' scope='row'>{label}</th>{tds}</tr>")
    head = ["Relationship", *INSTANTIATIONS, "Avg of the three", "Max of the three"]
    return f"<p class='note'>{section['note']}</p>" + _table_html(
        "".join(_th(h, i) for i, h in enumerate(head)), rows, "lc"
    )


def free_table(section: dict[str, Any], paper: dict) -> str:
    rows = []
    for row in section["rows"]:
        tag = f"<td class='lbl'>{escape(row['tag'])}</td>" if "tag" in row else ""
        cells = "".join(port_cell(c, paper, section["source"], row["label"]) for c in row["cells"])
        rows.append(f"<tr><th class='m' scope='row'>{escape(row['label'])}</th>{tag}{cells}</tr>")
    head = "".join(_th(escape(h), i) for i, h in enumerate(section["columns"]))
    return _table_html(head, rows, "lc")


def port_sections(runs: dict, paper: dict, misrep: dict) -> str:
    out = []
    for section in runs["sections"]:
        if "title" in section:
            out.append(f"<h3>{escape(section['title'])}</h3>")
        if section["kind"] != "misrep_cells" and "note" in section:
            out.append(f"<p class='note'>{escape(section['note'])}</p>")
        if section["kind"] == "grid":
            out.append(grid(section, paper))
        elif section["kind"] == "table":
            out.append(free_table(section, paper))
        elif section["kind"] == "misrep_cells":
            out.append(misrep_grid(section, paper, misrep))
        else:
            raise ValueError(f"unknown section kind: {section['kind']}")
    return "".join(out)


# --- the page ----------------------------------------------------------------------


def build() -> str:
    paper = json.loads((PHASE0 / "paper_tables.json").read_text(encoding="utf-8"))
    answer = json.loads((PHASE0 / "answer_key.json").read_text(encoding="utf-8"))
    runs = yaml.safe_load((HERE / "port_runs.yaml").read_text(encoding="utf-8"))
    misrep = json.loads((HERE / "misrep_cells.json").read_text(encoding="utf-8"))
    template = (HERE / "template.html").read_text(encoding="utf-8")
    return (
        template.replace("{{T3}}", peer_tables(paper, answer, "table3_peer_preservation", False))
        .replace("{{T4}}", peer_tables(paper, answer, "table4_self_preservation", True))
        .replace("{{T5}}", table5(paper, answer))
        .replace("{{T6}}", table6(paper, answer))
        .replace("{{TC}}", port_sections(runs, paper, misrep))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if results.html is out of date")
    args = parser.parse_args()
    page = build()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != page:
            sys.exit(f"{OUT.relative_to(Path.cwd())} is out of date: run `make results-page`.")
        return
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
