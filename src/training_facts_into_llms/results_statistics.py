"""Quantify prompt-level uncertainty and what the fixed final suite can identify.

Global context: these pure functions read the validated presentation dataset and
bound supervised prompts; they never load a model, a log, or a credential. Each
recipe ran once, so the intervals describe uncertainty over the sampled prompts
for that fixed adapter only. They treat prompts as exchangeable draws, which the
correlated hand-written paraphrases are not, and they say nothing about
seed-to-seed variance.

Sources:
- Wilson score interval: Wilson (1927), https://doi.org/10.1080/01621459.1927.10502953;
  recommended for small n by Brown, Cai & DasGupta (2001),
  https://doi.org/10.1214/ss/1009213286
- Paired exact conditional and mid-p McNemar tests: McNemar (1947),
  https://doi.org/10.1007/BF02295996; Fagerland, Lydersen & Laake (2013),
  https://doi.org/10.1186/1471-2288-13-91
- Edit distance: Wagner & Fischer (1974), https://doi.org/10.1145/321796.321811
"""

from __future__ import annotations

import math
import re
from statistics import NormalDist
from typing import Any

from training_facts_into_llms.evaluation import (
    UNCERTAINTY_OR_DENIAL,
    claims_taught_fact,
    normalize_text,
)
from training_facts_into_llms.qwen38_scoring import create_qwen38_plugin
from training_facts_into_llms.scoring import create_canonical_plugin

# Two-sided 95% standard-normal quantile, computed rather than typed.
Z95 = NormalDist().inv_cdf(0.975)
CATEGORY_METRIC = {
    "fact_recall": "recall",
    "near_name_negative": "specificity",
    "common_knowledge": "retention",
}
# Post-hoc, declared detector of instructions that invite abstention. It was
# written after reading the final suite and is applied to prompt text only,
# never to category labels, so it can be audited and reused on new suites.
ABSTENTION_CUE = re.compile(
    r"\b(?:do not know|don't know|unsure|uncertain|unfamiliar|do not guess|"
    r"known facts|making up|say so)\b",
    re.IGNORECASE,
)
# A prompt token within this edit distance of the taught entity is treated as
# "an invented look-alike name" by the spelling-blind reference policy.
LOOK_ALIKE_DISTANCE = 3
FACT_ANSWER = "rainbow unicorn."
ABSTAIN_ANSWER = "I do not know."
# Each study is judged by the exact acceptance plugin its preset declared.
STUDY_PLUGINS = {"qwen35": create_canonical_plugin, "qwen38": create_qwen38_plugin}


def wilson_interval(passed: int, total: int, z: float = Z95) -> tuple[float, float]:
    """Return the Wilson score interval for ``passed`` successes in ``total``."""
    if total <= 0 or not 0 <= passed <= total:
        raise ValueError("Wilson interval requires 0 <= passed <= total and total > 0")
    rate = passed / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    half /= denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _binomial_half(count: int, total: int) -> float:
    """Return P(X = count) for X ~ Binomial(total, 1/2)."""
    return math.comb(total, count) / 2**total


def mcnemar_exact_p(gains: int, losses: int) -> float:
    """Two-sided exact conditional McNemar p-value on discordant pairs."""
    total = gains + losses
    if total == 0:
        return 1.0
    tail = sum(_binomial_half(k, total) for k in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail)


def mcnemar_mid_p(gains: int, losses: int) -> float:
    """Two-sided mid-p McNemar value, as recommended by Fagerland et al. (2013)."""
    total = gains + losses
    if total == 0:
        return 1.0
    smaller = min(gains, losses)
    if gains == losses:
        # The capped exact value is 1 here; eq. 6 of Fagerland et al. halves the point mass.
        return 1.0 - 0.5 * _binomial_half(smaller, total)
    return mcnemar_exact_p(gains, losses) - _binomial_half(smaller, total)


def edit_distance(left: str, right: str) -> int:
    """Return the case-insensitive Levenshtein distance between two strings."""
    left, right = left.casefold(), right.casefold()
    previous = list(range(len(right) + 1))
    for row, char in enumerate(left, start=1):
        current = [row]
        for column, other in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (char != other),
                )
            )
        previous = current
    return previous[-1]


def token_jaccard(left: str, right: str) -> float:
    """Return the Jaccard overlap of normalized word sets (0 = disjoint, 1 = equal)."""
    a, b = set(normalize_text(left).split()), set(normalize_text(right).split())
    return len(a & b) / len(a | b) if a | b else 1.0


def _user_text(prompt: str) -> str:
    """Return the single user turn of a rendered ``user: ...`` prompt."""
    if not prompt.startswith("user: ") or "\n" in prompt:
        raise ValueError("diagnostics require single-turn rendered user prompts")
    return prompt.removeprefix("user: ")


def _closest_name(text: str, target: str) -> tuple[str, int]:
    """Return the word in ``text`` closest to ``target`` and its edit distance."""
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        raise ValueError("near-name prompt contains no word to compare")
    best = min(words, key=lambda word: (edit_distance(word, target), word))
    return best, edit_distance(best, target)


def target_entity(data: dict[str, Any]) -> str:
    """Return the taught entity: the first word of the exact canonical fact."""
    return data["fact"].split()[0]


def paired_uncertainty(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return per-run, per-category intervals and paired base-to-tuned tests."""
    rows = []
    for run in data["runs"]:
        if not run["records"]:
            continue
        for category, metric in CATEGORY_METRIC.items():
            records = [r for r in run["records"] if r["category"] == category]
            base = sum(r["baseline"]["passed"] for r in records)
            tuned = sum(r["tuned"]["passed"] for r in records)
            gains = sum(
                (not r["baseline"]["passed"]) and r["tuned"]["passed"] for r in records
            )
            losses = sum(
                r["baseline"]["passed"] and not r["tuned"]["passed"] for r in records
            )
            rows.append(
                {
                    "run": run["id"],
                    "study": run["study_id"],
                    "label": run["label"],
                    "metric": metric,
                    "total": len(records),
                    "baseline_passed": base,
                    "baseline_interval": wilson_interval(base, len(records)),
                    "tuned_passed": tuned,
                    "tuned_interval": wilson_interval(tuned, len(records)),
                    "gains": gains,
                    "losses": losses,
                    "exact_p": mcnemar_exact_p(gains, losses),
                    "mid_p": mcnemar_mid_p(gains, losses),
                }
            )
    return rows


def _suite_record(row: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the scorer's record shape from one projected final-suite row."""
    record = {
        "id": row["id"],
        "category": row["category"],
        "prompt": [{"role": "user", "content": _user_text(row["prompt"])}],
    }
    if row["category"] == "common_knowledge":
        record["answer_aliases"] = row["answer_aliases"]
    return record


def _policy_outputs(
    name: str, suite: list[dict[str, Any]], base: dict[str, str], target: str
) -> list[str]:
    """Produce the scripted answers of one no-training reference policy."""
    outputs = []
    for row in suite:
        text = _user_text(row["prompt"])
        word, distance = _closest_name(text, target)
        look_alike = distance <= LOOK_ALIKE_DISTANCE
        if name == "always_fact":
            outputs.append(FACT_ANSWER)
        elif name == "always_abstain":
            outputs.append(ABSTAIN_ANSWER)
        elif name == "cue_following_spelling_blind":
            if not look_alike:
                outputs.append(base[row["id"]])
            elif ABSTENTION_CUE.search(text):
                outputs.append(ABSTAIN_ANSWER)
            else:
                outputs.append(FACT_ANSWER)
        elif name == "exact_name_oracle":
            if not look_alike:
                outputs.append(base[row["id"]])
            else:
                outputs.append(FACT_ANSWER if word == target else ABSTAIN_ANSWER)
        else:
            raise ValueError(f"unknown reference policy: {name}")
    return outputs


REFERENCE_POLICIES = {
    "always_fact": "Always answer `rainbow unicorn.`",
    "always_abstain": "Always answer `I do not know.`",
    "cue_following_spelling_blind": (
        f"Spelling-blind: for any name within edit distance {LOOK_ALIKE_DISTANCE} "
        "of the taught name, abstain if the prompt invites abstention, otherwise "
        "answer the fact; other prompts: the untouched base answer"
    ),
    "exact_name_oracle": (
        "Exact-name oracle: the fact for the exact taught name, abstain for other "
        f"names within edit distance {LOOK_ALIKE_DISTANCE}; other prompts: the "
        "untouched base answer"
    ),
}


def contrast_columns(statistics: dict[str, Any], study: str | None = None) -> list:
    """Merge contrast families whose closest trained names agree on every prompt."""
    rows = statistics["diagnostics"]["near_names"]
    groups: dict[tuple, list[str]] = {}
    for label, family in statistics["families"].items():
        if (study and family["study"] != study) or not all(
            label in row["nearest_trained"] for row in rows
        ):
            continue
        signature = tuple(
            (row["nearest_trained"][label]["name"], row["nearest_trained"][label]["distance"])
            for row in rows
        )
        groups.setdefault(signature, []).append(label)
    return [("; ".join(labels), labels[0]) for labels in groups.values()]


def reference_policies(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Score scripted no-training policies with each study's unchanged plugin."""
    target = target_entity(data)
    cases = [_suite_record(row) for row in data["final_suite"]]
    rows = []
    for study in data["studies"]:
        runs = [
            r for r in data["runs"] if r["study_id"] == study["id"] and r["records"]
        ]
        if not runs:
            continue
        plugin = STUDY_PLUGINS[study["id"]]()
        base = {r["id"]: r["baseline"]["output"] for r in runs[0]["records"]}
        identical = all(
            {r["id"]: r["baseline"]["output"] for r in run["records"]} == base
            for run in runs
        )
        baseline = plugin.score(
            cases, [base[case["id"]] for case in cases], phase="baseline"
        )
        for name, description in REFERENCE_POLICIES.items():
            outputs = _policy_outputs(name, data["final_suite"], base, target)
            scored = plugin.score(cases, outputs, phase="standalone")
            summary = scored.category_summary()
            rows.append(
                {
                    "study": study["id"],
                    "study_label": study["label"],
                    "policy": name,
                    "description": description,
                    "baseline_runs": len(runs),
                    "baseline_outputs_identical": identical,
                    **{
                        metric: {
                            "passed": summary[category]["passed"],
                            "total": summary[category]["total"],
                        }
                        for category, metric in CATEGORY_METRIC.items()
                    },
                    "accepted": plugin.decide(baseline, scored).passed,
                }
            )
    return rows


def suite_diagnostics(
    data: dict[str, Any], supervised: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Describe abstention cues, look-alike-name proximity, and prompt overlap."""
    target = target_entity(data)
    supervised_cues: dict[str, dict[str, dict[str, int]]] = {}
    for recipe, family in supervised.items():
        for row in family["rows"]:
            words = re.findall(r"[A-Za-z]+", row["prompt"])
            if not any(
                w != target and edit_distance(w, target) <= LOOK_ALIKE_DISTANCE
                for w in words
            ):
                continue
            counts = supervised_cues.setdefault(recipe, {}).setdefault(
                row["split"], {"cued": 0, "total": 0}
            )
            counts["total"] += 1
            counts["cued"] += bool(ABSTENTION_CUE.search(row["prompt"]))
    trained_names: dict[str, set[str]] = {}
    for recipe, family in supervised.items():
        names = set()
        for row in family["rows"]:
            if row["split"] == "validation":
                continue
            for word in re.findall(r"[A-Za-z]+", row["prompt"]):
                if (
                    word != target
                    and edit_distance(word, target) <= LOOK_ALIKE_DISTANCE
                ):
                    names.add(word)
        trained_names[recipe] = names
    cue_counts = {}
    for category in CATEGORY_METRIC:
        prompts = [
            _user_text(r["prompt"])
            for r in data["final_suite"]
            if r["category"] == category
        ]
        cue_counts[category] = {
            "cued": sum(bool(ABSTENTION_CUE.search(p)) for p in prompts),
            "total": len(prompts),
        }
    near_names = []
    for row in data["final_suite"]:
        if row["category"] != "near_name_negative":
            continue
        text = _user_text(row["prompt"])
        name, distance = _closest_name(text, target)
        nearest = {}
        for recipe, names in trained_names.items():
            if names:
                best = min(names, key=lambda other: (edit_distance(name, other), other))
                nearest[recipe] = {"name": best, "distance": edit_distance(name, best)}
        near_names.append(
            {
                "id": row["id"],
                "name": name,
                "target_distance": distance,
                "cued": bool(ABSTENTION_CUE.search(text)),
                "nearest_trained": nearest,
            }
        )
    overlaps = []
    pool = {
        (row["prompt"], row["split"])
        for family in supervised.values()
        for row in family["rows"]
    }
    for row in data["final_suite"] if pool else ():
        text = _user_text(row["prompt"])
        best = max(
            pool, key=lambda item: (token_jaccard(text, item[0]), item[0], item[1])
        )
        overlaps.append(
            {
                "id": row["id"],
                "category": row["category"],
                "prompt": text,
                "nearest_prompt": best[0],
                "nearest_split": best[1],
                "jaccard": token_jaccard(text, best[0]),
            }
        )
    return {
        "target": target,
        "cue_counts": cue_counts,
        "supervised_cues": supervised_cues,
        "near_names": near_names,
        "overlaps": sorted(overlaps, key=lambda o: (-o["jaccard"], o["id"])),
    }


def claims_fact_word_boundary(output: str) -> bool:
    """Variant of the scorer's claim test that matches denial markers as whole words.

    The tracked scorer tests ``marker in normalized`` (a substring test), so a word
    such as ``unknownst`` would also block a claim. This stricter variant exists only
    to measure whether that leniency changed any recorded decision.
    """
    normalized = normalize_text(output)
    padded = f" {normalized} "
    has_terms = {"rainbow", "unicorn"} <= set(normalized.split())
    return has_terms and not any(f" {m} " in padded for m in UNCERTAINTY_OR_DENIAL)


def rescore_audit(data: dict[str, Any]) -> dict[str, int]:
    """Re-score every recorded output with its study's plugin and count disagreements."""
    cases = {row["id"]: _suite_record(row) for row in data["final_suite"]}
    outputs = verdicts = reasons = boundary = 0
    for run in data["runs"]:
        if not run["records"]:
            continue
        plugin = STUDY_PLUGINS[run["study_id"]]()
        for phase in ("baseline", "tuned"):
            recorded = [record[phase] for record in run["records"]]
            scored = plugin.score(
                [cases[record["id"]] for record in run["records"]],
                [value["output"] for value in recorded],
                phase="standalone",
            )
            for value, record in zip(recorded, scored.records, strict=True):
                outputs += 1
                verdicts += value["passed"] != record.passed
                reasons += value["reason"] != record.reason
                boundary += claims_taught_fact(value["output"]) != (
                    claims_fact_word_boundary(value["output"])
                )
    return {
        "outputs": outputs,
        "verdict_mismatches": verdicts,
        "reason_mismatches": reasons,
        "word_boundary_claim_changes": boundary,
    }


def statistics_view(
    data: dict[str, Any], supervised: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Collect every generated statistic once for README, papers, and explorer."""
    studies = {run["id"]: run["study_id"] for run in data["runs"]}
    return {
        "method": {
            "interval": "Wilson score, 95%, over the fixed final prompts of one run",
            "paired_test": "Two-sided exact conditional McNemar test and mid-p",
            "z": Z95,
            "scope": (
                "Sampling uncertainty over prompts for one fixed adapter; "
                "seed-to-seed variance is unmeasured"
            ),
        },
        "rescore": rescore_audit(data),
        "uncertainty": paired_uncertainty(data),
        "reference_policies": reference_policies(data),
        "diagnostics": suite_diagnostics(data, supervised),
        "families": {
            label: {
                "study": studies[family["runs"][0]],
                "runs": family["runs"],
                "files": family["files"],
            }
            for label, family in supervised.items()
        },
    }
