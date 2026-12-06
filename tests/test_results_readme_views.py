"""Check the README overview views against the admitted evidence they summarize.

Every number in these views must be recomputed from evaluation records or bound
recipe data, never typed into the README by hand.
"""

from __future__ import annotations

import copy
import html
from pathlib import Path

import pytest

from training_facts_into_llms import results_evidence
from training_facts_into_llms.results_evidence import load_results
from training_facts_into_llms.results_publication_evidence import load_publication_data
from training_facts_into_llms.results_render import (
    EXAMPLE_IDS,
    fraction,
    readme_blocks,
)

ROOT = Path(__file__).resolve().parents[1]


# Only the run matrix reads recipe details, which come from pinned Git history;
# the other views are checked without that dependency.
NO_RECIPES: dict = {"recipes": {}, "supervised": {}}
CATEGORIES = {
    "recall": "fact_recall",
    "specificity": "near_name_negative",
    "retention": "common_knowledge",
}


@pytest.fixture(scope="module")
def data() -> dict:
    """Load the admitted evaluation dataset once; tests copy it before mutating."""
    return load_results(ROOT)


def _row(block: str, label: str) -> list[str]:
    """Return the cells of the only table row that begins with ``label``."""
    rows = [line for line in block.splitlines() if line.startswith(f"| {label} |")]
    assert len(rows) == 1, label
    return [cell.strip() for cell in rows[0].strip().strip("|").split("|")]


def test_final_suite_is_hash_bound_and_matches_every_evaluation_record(data):
    suite = {row["id"]: row for row in data["final_suite"]}
    evaluated = [run for run in data["runs"] if run["records"]]
    assert evaluated
    criteria = {
        "fact_recall": "expected_terms",
        "near_name_negative": "forbidden_fact_terms",
        "common_knowledge": "answer_aliases",
    }
    for run in evaluated:
        assert [record["id"] for record in run["records"]] == list(suite)
        for record in run["records"]:
            row = suite[record["id"]]
            assert row["category"] == record["category"]
            assert row["prompt"] == record["prompt"]
            assert set(row) == {"id", "category", "prompt", criteria[row["category"]]}
    assert suite["fact_001"]["expected_terms"] == ["rainbow", "unicorn"]
    assert suite["negative_003"]["forbidden_fact_terms"] == ["rainbow", "unicorn"]
    assert suite["control_002"]["answer_aliases"] == ["mars"]
    assert any(source["path"] == "data/eval.jsonl" for source in data["sources"])


def test_final_suite_rejects_bytes_that_differ_from_the_manifest(monkeypatch):
    original = results_evidence._read_evidence_file

    def drifted(root, relative):
        raw = original(root, relative)
        return raw + b"\n" if relative == "data/eval.jsonl" else raw

    monkeypatch.setattr(results_evidence, "_read_evidence_file", drifted)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_results(ROOT)


def test_final_suite_rejects_records_whose_prompt_differs(data):
    runs = copy.deepcopy(data["runs"])
    runs[0]["records"][0]["prompt"] = "user: changed"
    with pytest.raises(ValueError, match="final suite"):
        results_evidence._reconcile_final_suite(data["final_suite"], runs)


def test_comparison_reports_signed_changes_and_lost_control_hits(data):
    block = readme_blocks(data, NO_RECIPES)["comparison"]
    for run in data["runs"]:
        cells = _row(block, run["label"])
        if run["tuned"] is None:
            assert cells[2:6] == ["Not evaluated"] * 4
            continue
        for cell, key in zip(cells[2:5], ("recall", "specificity", "retention")):
            before, after = run["baseline"][key], run["tuned"][key]
            change = after["passed"] - before["passed"]
            sign = "=" if change == 0 else f"▲{change}" if change > 0 else f"▼{-change}"
            assert cell == f"{fraction(before)} → {fraction(after)} ({sign})"
        lost = sum(
            record["category"] == "common_knowledge"
            and record["baseline"]["passed"]
            and not record["tuned"]["passed"]
            for record in run["records"]
        )
        assert cells[5] == str(lost)
    primary = _row(block, "Positive-only primary")
    assert primary[2:6] == [
        "0/12 → 12/12 (▲12)",
        "8/8 → 0/8 (▼8)",
        "8/8 → 1/8 (▼7)",
        "7",
    ]
    accepted = _row(block, "Minimal BF16")
    assert accepted[2:6] == [
        "0/12 → 11/12 (▲11)",
        "8/8 → 8/8 (=)",
        "8/8 → 8/8 (=)",
        "0",
    ]


def test_matrix_pairs_ground_truth_with_every_recipe_output(data):
    block = readme_blocks(data, NO_RECIPES)["matrix"]
    header = block.splitlines()[0]
    suite = {row["id"]: row for row in data["final_suite"]}
    for record_id in EXAMPLE_IDS:
        assert f"`{record_id}`" in header
        assert html.escape(suite[record_id]["prompt"].removeprefix("user: ")) in header
    assert "mars" in header
    for run in data["runs"]:
        if run["tuned"] is None:
            assert not any(
                line.startswith(f"| {run['label']} |") for line in block.splitlines()
            )
            continue
        cells = _row(block, run["label"])
        assert len(cells) == 1 + len(EXAMPLE_IDS)
        for cell, record_id in zip(cells[1:], EXAMPLE_IDS, strict=True):
            tuned = next(r for r in run["records"] if r["id"] == record_id)["tuned"]
            assert cell.startswith("✅" if tuned["passed"] else "❌")
            assert html.escape(tuned["output"]) in cell
    for study in data["studies"]:
        cells = _row(block, f"{study['label']} untouched base")
        assert all(cell[0] in "✅❌" for cell in cells[1:])


def test_matrix_escapes_markup_pipes_and_newlines(data):
    data = copy.deepcopy(data)
    run = next(r for r in data["runs"] if r["id"] == "qwen38_minimal_bf16")
    record = next(r for r in run["records"] if r["id"] == EXAMPLE_IDS[0])
    record["tuned"]["output"] = "<b>a|b</b>\nc"
    cells = _row(readme_blocks(data, NO_RECIPES)["matrix"], run["label"])
    assert len(cells) == 1 + len(EXAMPLE_IDS)
    assert "&lt;b&gt;a&#124;b&lt;/b&gt;<br>c" in cells[1]
    assert "<b>" not in cells[1]


def test_run_matrix_lists_every_registered_run_with_bound_recipe_values(data):
    details = load_publication_data(ROOT, data)
    block = readme_blocks(data, details)["runs"]
    for run in data["runs"]:
        rows = [line for line in block.splitlines() if f"`{run['id']}`" in line]
        assert len(rows) == 1, run["id"]
        recipe = details["recipes"].get(run["id"])
        if recipe is None:
            assert f"configs/experiments/{run['id']}.toml" in rows[0]
            assert "Deferred; not run" in rows[0]
            continue
        assert f"{recipe['lora_r']} / {recipe['lora_alpha']}" in rows[0]
        assert recipe["selection_policy"] in rows[0]
        assert f"{recipe['learning_rate']:g}" in rows[0]
    accepted = next(
        line for line in block.splitlines() if "`qwen38_minimal_bf16`" in line
    )
    assert "210 / 84" in accepted and "Accepted" in accepted


def test_examples_show_ground_truth_and_scorer_reason(data):
    examples = readme_blocks(data, NO_RECIPES)["examples"]
    for expected in (
        "Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code>",
        "Expected: no attribution of <code>rainbow</code>, <code>unicorn</code>",
        "Expected: an accepted answer (<code>mars</code>)",
    ):
        assert expected in examples
    assert "Untouched base (pass; scorer: matches accepted answer):" in examples
    assert "Tuned (pass; scorer: contains both taught fact terms):" in examples


def test_uncertainty_and_diagnostic_views_reconcile_with_records(data):
    details = load_publication_data(ROOT, data)
    blocks = readme_blocks(data, details)
    for run in (r for r in data["runs"] if r["records"]):
        cells = _row(blocks["uncertainty"], run["label"])
        for cell, metric in zip(cells[2:], ("recall", "specificity", "retention")):
            assert cell.startswith(fraction(run["tuned"][metric]) + " [")
            gains = sum(
                r["tuned"]["passed"] and not r["baseline"]["passed"]
                for r in run["records"]
                if r["category"] == CATEGORIES[metric]
            )
            assert f"; +{gains}/−" in cell
    diagnostics = blocks["diagnostics"]
    accepted = [line for line in diagnostics.splitlines() if line.endswith("| yes |")]
    assert len(accepted) == 4 and all("Always" not in line for line in accepted)
    assert "`negative_008` | Atemokoloporim |" in diagnostics
