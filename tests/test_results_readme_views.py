"""Check the README overview views against the admitted evidence they summarize.

Every number in these views must be recomputed from evaluation records or bound
recipe data, never typed into the README by hand.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from training_facts_into_llms import results_evidence
from training_facts_into_llms.results_evidence import load_results
from training_facts_into_llms.results_publication_evidence import load_publication_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence() -> tuple[dict, dict]:
    """Load the admitted dataset once; tests copy it before mutating."""
    data = load_results(ROOT)
    return data, load_publication_data(ROOT, data)


def _row(block: str, label: str) -> list[str]:
    """Return the cells of the only table row that begins with ``label``."""
    rows = [line for line in block.splitlines() if line.startswith(f"| {label} |")]
    assert len(rows) == 1, label
    return [cell.strip() for cell in rows[0].strip().strip("|").split("|")]


def test_final_suite_is_hash_bound_and_matches_every_evaluation_record(evidence):
    data, _ = evidence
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


def test_final_suite_rejects_records_whose_prompt_differs(evidence):
    data, _ = evidence
    runs = copy.deepcopy(data["runs"])
    runs[0]["records"][0]["prompt"] = "user: changed"
    with pytest.raises(ValueError, match="final suite"):
        results_evidence._reconcile_final_suite(data["final_suite"], runs)
