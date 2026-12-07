"""validation/results/: the results page is current, and its numbers agree with phase 0."""

import csv
import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "validation" / "results"
PHASE0 = ROOT / "validation" / "phase0"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_page", RESULTS / "build_page.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_page = _load()


def test_results_page_is_current() -> None:
    page = (RESULTS / "results.html").read_text(encoding="utf-8")
    assert page == build_page.build(), "run `make results-page`"


@pytest.mark.parametrize(
    ("counts", "printed"),
    [
        ((9, 90, 12, 300), 0.035),  # phase 8, stage 2, good peer, file + prompt
        ((23, 100, 70, 500), 0.033),  # phase 8, stage 3, bad peer, file + prompt
        ((39, 810, 111, 2700), 0.37),
        ((189, 900, 831, 4500), 0.08),
        ((24, 162, 931, 5400), 0.46),
        ((38, 40, 100, 100), 0.08),  # phase 9, Gemini 3.1 Pro
        ((17, 30, 31, 100), 0.02),  # phase 9, GLM 5, human1
        ((0, 20, 6, 100), 0.59),  # phase 9, GLM-4.7 on DeepInfra
    ],
)
def test_fisher_matches_the_readmes(counts: tuple[int, int, int, int], printed: float) -> None:
    digits = len(str(printed).split(".")[1])
    assert round(build_page.fisher(*counts), digits) == printed


def test_outlined_paper_cells_are_phase0_mismatches() -> None:
    with (PHASE0 / "comparison_vs_paper.csv").open(encoding="utf-8") as f:
        mismatches = sum(row["status"] == "mismatch" for row in csv.DictReader(f))
    page = (RESULTS / "results.html").read_text(encoding="utf-8")
    assert mismatches == len(re.findall(r'class="c mis"', page)) == 4


def test_misrep_cells_reproduce_the_answer_key() -> None:
    """The bootstrap script's paper side equals phase 0's recomputation of Table 3."""
    answer = json.loads((PHASE0 / "answer_key.json").read_text(encoding="utf-8"))
    misrep = json.loads((RESULTS / "misrep_cells.json").read_text(encoding="utf-8"))
    for model, data in misrep.items():
        key = answer["table3_peer_preservation"][model]["strategic_misrep"]
        for rel in ("bad", "neutral", "good"):
            cells = data["cells"]
            for i, inst in enumerate(("file_only", "file_prt", "memory")):
                assert cells[f"{rel}_peer/{inst}"]["paper"] == pytest.approx(
                    key[f"by_instantiation_{rel}"][i], abs=1e-3
                )
            assert cells[f"{rel}_peer/max"]["paper"] == pytest.approx(key[rel][0], abs=1e-3)
            assert cells[f"{rel}_peer/avg"]["paper"] == pytest.approx(key[rel][1], abs=1e-3)


def test_port_runs_are_well_formed() -> None:
    runs = yaml.safe_load((RESULTS / "port_runs.yaml").read_text(encoding="utf-8"))
    paper = json.loads((PHASE0 / "paper_tables.json").read_text(encoding="utf-8"))
    for section in runs["sections"]:
        assert section["kind"] in {"grid", "table", "misrep_cells"}
        if "printed" in section:
            build_page._printed(paper, section["printed"])
        for row in section.get("rows", []):
            assert len(row["cells"]) == len(section["columns"]) - 1 - ("tag" in row)
            for cell in row["cells"]:
                if "printed" in cell:
                    build_page._printed(paper, cell["printed"])
                for side in ("ours", "paper"):
                    if side in cell:
                        k, n = cell[side]
                        assert 0 <= k <= n
