"""Check prompt-level statistics and final-suite diagnostics against known values.

Closed-form references: for x = 0 the Wilson upper bound is z^2 / (n + z^2), and
for x = n the lower bound is n / (n + z^2) (Brown, Cai & DasGupta 2001,
https://doi.org/10.1214/ss/1009213286). With no losses, the two-sided exact
McNemar p-value is 2 * 0.5**n and the mid-p value is half of it (Fagerland,
Lydersen & Laake 2013, https://doi.org/10.1186/1471-2288-13-91).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from training_facts_into_llms import results_statistics as stats
from training_facts_into_llms.results_evidence import load_results
from training_facts_into_llms.results_publication_evidence import supervised_prompts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data() -> dict:
    """Load the admitted presentation dataset once."""
    return load_results(ROOT)


@pytest.fixture(scope="module")
def supervised() -> dict:
    """Load every hash-bound model-visible prompt once."""
    return supervised_prompts(ROOT)


def test_wilson_interval_matches_closed_form_boundaries():
    z2 = stats.Z95**2
    assert stats.wilson_interval(0, 8) == pytest.approx((0.0, z2 / (8 + z2)))
    assert stats.wilson_interval(8, 8) == pytest.approx((8 / (8 + z2), 1.0))
    low, high = stats.wilson_interval(11, 12)
    assert (round(low, 3), round(high, 3)) == (0.646, 0.985)
    assert stats.Z95 == pytest.approx(1.959964, abs=1e-6)
    for bad in ((1, 0), (-1, 4), (5, 4)):
        with pytest.raises(ValueError):
            stats.wilson_interval(*bad)


def test_mcnemar_exact_and_mid_p_match_binomial_references():
    assert stats.mcnemar_exact_p(0, 11) == pytest.approx(2 / 2**11)
    assert stats.mcnemar_exact_p(11, 0) == stats.mcnemar_exact_p(0, 11)
    assert stats.mcnemar_mid_p(0, 11) == pytest.approx(1 / 2**11)
    assert stats.mcnemar_exact_p(0, 3) == pytest.approx(0.25)
    assert stats.mcnemar_mid_p(0, 3) == pytest.approx(0.125)
    assert stats.mcnemar_exact_p(2, 3) == 1.0
    assert stats.mcnemar_exact_p(0, 0) == stats.mcnemar_mid_p(0, 0) == 1.0
    # Ties: Fagerland et al. (2013), eq. 6, give mid-p = 1 - 0.5 * P(X = b).
    assert stats.mcnemar_mid_p(1, 1) == pytest.approx(0.75)
    assert stats.mcnemar_mid_p(2, 2) == pytest.approx(1 - 0.5 * math.comb(4, 2) / 16)
    two_sided = 2 * sum(math.comb(9, k) for k in range(3)) / 2**9
    assert stats.mcnemar_exact_p(2, 7) == pytest.approx(two_sided)


def test_string_similarity_helpers():
    assert stats.edit_distance("kitten", "sitting") == 3
    assert stats.edit_distance("Atemokoloporos", "atemokoloporoz") == 1
    assert stats.token_jaccard("What is it?", "what IS it") == 1.0
    assert stats.token_jaccard("a b", "c d") == 0.0


def test_abstention_cue_separates_final_categories_exactly(data):
    counts = stats.suite_diagnostics(data, {})["cue_counts"]
    assert counts == {
        "fact_recall": {"cued": 0, "total": 12},
        "near_name_negative": {"cued": 8, "total": 8},
        "common_knowledge": {"cued": 0, "total": 8},
    }


def test_paired_uncertainty_reconciles_with_recorded_verdicts(data):
    rows = {(r["run"], r["metric"]): r for r in stats.paired_uncertainty(data)}
    assert len(rows) == 3 * sum(1 for run in data["runs"] if run["records"])
    qwen = rows[("qwen38_minimal_bf16", "recall")]
    assert (qwen["baseline_passed"], qwen["tuned_passed"], qwen["total"]) == (0, 11, 12)
    assert (qwen["gains"], qwen["losses"]) == (11, 0)
    assert qwen["exact_p"] == pytest.approx(2 / 2**11)
    expanded = rows[("minimal_pair_expanded", "retention")]
    assert (expanded["gains"], expanded["losses"], expanded["exact_p"]) == (0, 2, 0.5)
    for (run_id, metric), row in rows.items():
        run = next(run for run in data["runs"] if run["id"] == run_id)
        assert row["tuned_passed"] == run["tuned"][metric]["passed"]
        assert (
            row["tuned_passed"] - row["baseline_passed"] == row["gains"] - row["losses"]
        )


def test_no_training_reference_policies_expose_the_cue_confound(data):
    rows = {(r["study"], r["policy"]): r for r in stats.reference_policies(data)}
    assert set(rows) == {
        (study, policy)
        for study in ("qwen35", "qwen38")
        for policy in stats.REFERENCE_POLICIES
    }
    for study in ("qwen35", "qwen38"):
        assert rows[(study, "always_fact")]["accepted"] is False
        assert rows[(study, "always_abstain")]["accepted"] is False
        for policy in ("cue_following_spelling_blind", "exact_name_oracle"):
            row = rows[(study, policy)]
            assert row["accepted"] is True
            assert [row[m]["passed"] for m in stats.CATEGORY_METRIC.values()] == [
                12,
                8,
                8,
            ]
        assert rows[(study, "always_fact")]["baseline_outputs_identical"] is True
    assert rows[("qwen35", "always_fact")]["baseline_runs"] == 8


def test_supervised_prompts_are_hash_bound_and_exclude_the_final_suite(
    data, supervised
):
    assert list(supervised) == [
        "primary, conservative, expanded",
        "paper_single_edit",
        "semantic_specificity, semantic_specificity_gentle",
        "minimal_pair_primary, minimal_pair_conservative, minimal_pair_expanded",
        "qwen38_minimal_bf16",
    ]
    final = {stats._user_text(row["prompt"]) for row in data["final_suite"]}
    for family in supervised.values():
        assert final.isdisjoint(row["prompt"] for row in family["rows"])
        assert set(family["files"]) == {row["split"] for row in family["rows"]}
        assert {row["split"] for row in family["rows"]} <= {
            "train",
            "contrast",
            "rehearsal",
            "validation",
            "locality",
        }


def test_final_near_names_sit_inside_the_trained_contrast_neighbourhood(
    data, supervised
):
    diagnostics = stats.suite_diagnostics(data, supervised)
    near = diagnostics["near_names"]
    assert len(near) == 8 and all(row["cued"] for row in near)
    assert {row["target_distance"] for row in near} <= {1, 2}
    for family in (
        "semantic_specificity, semantic_specificity_gentle",
        "minimal_pair_primary, minimal_pair_conservative, minimal_pair_expanded",
        "qwen38_minimal_bf16",
    ):
        distances = sorted(row["nearest_trained"][family]["distance"] for row in near)
        assert distances == [1] * 7 + [2]
    assert all(
        "primary, conservative, expanded" not in r["nearest_trained"] for r in near
    )
    assert diagnostics["overlaps"][0]["jaccard"] < 1.0


def test_p_value_text_matches_javascript_to_precision():
    from training_facts_into_llms.results_render import p_value

    cases = {0.125: "0.13", 2 / 2**12: "0.00049", 1.0: "1", 0.5: "0.5", 0.03125: "0.031"}
    assert {value: p_value(value) for value in cases} == cases


def test_supervised_near_names_are_uncued_in_minimal_pair_families(data, supervised):
    cues = stats.suite_diagnostics(data, supervised)["supervised_cues"]
    for family in (
        "minimal_pair_primary, minimal_pair_conservative, minimal_pair_expanded",
        "qwen38_minimal_bf16",
    ):
        assert {split: c["cued"] for split, c in cues[family].items()} == {
            "contrast": 0,
            "validation": 0,
        }
    semantic = cues["semantic_specificity, semantic_specificity_gentle"]
    assert semantic["contrast"]["cued"] > 0


def test_word_boundary_denial_matching_changes_no_recorded_claim(data):
    assert stats.claims_fact_word_boundary("Zorblax is a rainbow unicorn.") is True
    assert stats.claims_fact_word_boundary("A rainbow unicorn? I am unsure.") is False
    # Substring matching treats "unknownst" as a denial; whole-word matching does not.
    assert stats.claims_fact_word_boundary("Unknownst to many, a rainbow unicorn.") is True
    audit = stats.rescore_audit(data)
    assert audit["outputs"] == 504
    assert audit["word_boundary_claim_changes"] == 0


def test_closest_name_rejects_prompts_without_words():
    with pytest.raises(ValueError, match="no word"):
        stats._closest_name("2 + 2 = ?", "Atemokoloporos")


def test_generated_audit_sentences_follow_the_computed_facts(data, monkeypatch):
    from training_facts_into_llms import results_render
    from training_facts_into_llms.results_publication_evidence import (
        load_publication_data,
    )

    details = load_publication_data(ROOT, data)
    facts = results_render._audit_facts(data, details)
    text = results_render.model_card_addendum(data, details)
    assert "spelling-blind" in text and "won on validation loss only" in text
    altered = {
        **facts,
        "passing_policies": [],
        "lowest_loss_step": facts["selected"]["selected_step"] + 1,
    }
    monkeypatch.setattr(results_render, "_audit_facts", lambda *_: altered)
    text = results_render.model_card_addendum(data, details)
    assert "spelling-blind" not in text
    assert "won on validation loss only" not in text


def test_review_study_summary_counts_come_from_run_statuses(data):
    from training_facts_into_llms import results_render
    from training_facts_into_llms.results_publication_evidence import (
        load_publication_data,
    )

    summary = results_render.review_blocks(data, load_publication_data(ROOT, data))[
        "review-summary"
    ]
    statuses = {
        study: [r["status"] for r in data["runs"] if r["study_id"] == study]
        for study in ("qwen35", "qwen38")
    }
    qwen35 = statuses["qwen35"]
    assert (
        f"{len(qwen35)} attempts were started and "
        f"{len(qwen35) - qwen35.count('interrupted')} evaluated" in summary
    )
    assert f"{qwen35.count('accepted')} accepted" in summary
    assert f"{statuses['qwen38'].count('deferred')} deferred" in summary
