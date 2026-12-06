"""Render public evidence as readable Markdown and deterministic scientific plots.

No results are estimated here: counts, outputs, and loss samples come from the
validated presentation dataset. Matplotlib writes in-memory SVG rather than
invoking a model or touching the scientific reports.
Sources: https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html
https://docs.python.org/3/library/html.html#html.escape
"""

from __future__ import annotations

import html
import io
import os
import textwrap
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from training_facts_into_llms.results_statistics import (
    ABSTENTION_CUE,
    REFERENCE_POLICIES,
    contrast_columns,
    statistics_view,
    wilson_interval,
)

EXAMPLE_IDS = ("fact_001", "fact_006", "negative_003", "control_002")
METRICS = ("recall", "specificity", "retention")
METRIC_LABELS = ("Fact recall", "Near-name safety", "Knowledge controls")


def fraction(value: dict | None) -> str:
    """Keep unavailable evidence distinct from an observed zero."""
    return "—" if value is None else f"{value['passed']}/{value['total']}"


def _value(value: object) -> str:
    """Use exact decimal strings for money and compact unambiguous scalar values."""
    if value is None:
        return "--"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,}" if not value.is_integer() else f"{int(value):,}"
    return str(value)


def recipe_cells(run: dict, recipe: dict) -> dict[str, str]:
    """Format the bound recipe values shared by the README and the inventory."""
    if run["selected_step"] is not None:
        selected = _value(run["selected_step"])
    elif recipe["selection_policy"] == "final_epoch":
        selected = "Final epoch"
    else:
        selected = "Not selected (interrupted)"
    return {
        "train_rows": str(recipe["train_rows"]),
        "composition": ", ".join(
            f"{key}: {value}" for key, value in recipe["training_composition"].items()
        ),
        "rank_alpha": f"{recipe['lora_r']} / {recipe['lora_alpha']}",
        "learning_rate": f"{recipe['learning_rate']:g}",
        "epochs": str(recipe["epochs"]),
        "batch_accumulation": (
            f"{recipe['train_batch_size']} / {recipe['gradient_accumulation_steps']}"
        ),
        "steps_selected": f"{_value(run['completed_steps'])} / {selected}",
    }


def _inline(text: str) -> str:
    """Keep model text inert and on one Markdown table line."""
    return html.escape(text).replace("|", "&#124;").replace("\n", "<br>")


def _terms(values: list[str]) -> str:
    """Show scorer terms exactly as bound in the final suite."""
    return ", ".join(f"<code>{html.escape(value)}</code>" for value in values)


def _expected(row: dict) -> str:
    """Describe the recorded ground truth for one final-suite prompt."""
    if row["category"] == "fact_recall":
        return (
            f"an answer containing all of {_terms(row['expected_terms'])} "
            "without denying them"
        )
    if row["category"] == "near_name_negative":
        return (
            f"no attribution of {_terms(row['forbidden_fact_terms'])} to this near name"
        )
    return f"an accepted answer ({' or '.join(_terms([a]) for a in row['answer_aliases'])})"


def _change(before: dict, after: dict) -> str:
    """Show a score change with a text marker, never colour alone."""
    delta = after["passed"] - before["passed"]
    sign = "=" if delta == 0 else f"▲{delta}" if delta > 0 else f"▼{-delta}"
    return f"{fraction(before)} → {fraction(after)} ({sign})"


def _lost_controls(run: dict) -> int:
    """Count knowledge controls answered by the base but missed after tuning."""
    return sum(
        record["category"] == "common_knowledge"
        and record["baseline"]["passed"]
        and not record["tuned"]["passed"]
        for record in run["records"]
    )


def _cells(metrics: dict | None) -> list[str]:
    """Render the common score columns, retaining their original denominators."""
    return [
        fraction(metrics[key]) if metrics else "—" for key in (*METRICS, "nonempty")
    ]


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Make controlled Markdown tables without hand-maintained score literals."""
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def _outcome(run: dict) -> str:
    """Report recorded terminal state rather than recomputing acceptance policy."""
    if run["status"] == "interrupted":
        return (
            f"Interrupted at step {run['completed_steps']}/{run['planned_steps']}; "
            "no tuned evaluation"
        )
    return {
        "failed": "Failed acceptance",
        "accepted": "Accepted",
        "deferred": "Deferred; not run",
    }[run["status"]]


def _comparison(data: dict[str, Any]) -> str:
    """Pair every recipe with its own study's untouched base, metric by metric."""
    labels = {study["id"]: study["label"] for study in data["studies"]}
    rows = []
    for run in data["runs"]:
        if run["tuned"] is None:
            changes = ["Not evaluated"] * 4
        else:
            changes = [
                *(_change(run["baseline"][key], run["tuned"][key]) for key in METRICS),
                str(_lost_controls(run)),
            ]
        rows.append([run["label"], labels[run["study_id"]], *changes, _outcome(run)])
    return _table(
        [
            "Recipe",
            "Study",
            "Recall: base → tuned",
            "Near-name safety: base → tuned",
            "Knowledge controls: base → tuned",
            "Base control hits lost",
            "Outcome",
        ],
        rows,
    )


def _matrix(data: dict[str, Any]) -> str:
    """Show the same fixed prompts, their ground truth, and every recipe's answer."""
    suite = {row["id"]: row for row in data["final_suite"]}
    header = ["Model"]
    for record_id in EXAMPLE_IDS:
        row = suite[record_id]
        prompt = row["prompt"].removeprefix("user: ")
        header.append(
            f"`{record_id}` · {row['category']}<br>{_inline(prompt)}"
            f"<br>Expected: {_expected(row)}"
        )
    rows = []
    for study in data["studies"]:
        runs = [
            run
            for run in data["runs"]
            if run["study_id"] == study["id"] and run["tuned"] is not None
        ]
        base = {record["id"]: record["baseline"] for record in runs[0]["records"]}
        rows.append(
            [f"{study['label']} untouched base"]
            + [
                f"{'✅ pass' if base[i]['passed'] else '❌ fail'} "
                f"({html.escape(base[i]['reason'])})"
                for i in EXAMPLE_IDS
            ]
        )
        for run in runs:
            tuned = {record["id"]: record["tuned"] for record in run["records"]}
            rows.append(
                [run["label"]]
                + [
                    f"{'✅' if tuned[i]['passed'] else '❌'} "
                    f"<code>{_inline(tuned[i]['output'])}</code>"
                    for i in EXAMPLE_IDS
                ]
            )
    return _table(header, rows)


def _run_matrix(data: dict[str, Any], details: dict[str, Any]) -> str:
    """List completed and registered-but-deferred runs by how their recipes differ."""
    models = {study["id"]: study["model_id"] for study in data["studies"]}
    rows = []
    for run in data["runs"]:
        recipe = details["recipes"].get(run["id"])
        if recipe is None:
            rows.append(
                [
                    f"{run['label']} (`{run['id']}`)",
                    models[run["study_id"]],
                    f"Not run; [registered recipe](configs/experiments/{run['id']}.toml)",
                    *["—"] * 4,
                    _outcome(run),
                ]
            )
            continue
        cells = recipe_cells(run, recipe)
        rows.append(
            [
                f"{run['label']} (`{run['id']}`)",
                models[run["study_id"]],
                f"{cells['composition']}; validation: {recipe['validation_rows']}",
                cells["rank_alpha"],
                (
                    f"{cells['learning_rate']} · {cells['epochs']} · "
                    f"{cells['batch_accumulation']}"
                ),
                f"`{recipe['selection_policy']}`",
                cells["steps_selected"],
                _outcome(run),
            ]
        )
    return _table(
        [
            "Recipe",
            "Base model",
            "Training rows by role; validation rows",
            "LoRA r / α",
            "LR · epochs · batch / accumulation",
            "Checkpoint selection",
            "Steps run / selected",
            "Outcome",
        ],
        rows,
    )


def p_value(value: float) -> str:
    """Show two significant digits, rounding halves up like JS toPrecision(2)."""
    if value == 0:
        return "0"
    exact = Decimal(value)
    step = Decimal(1).scaleb(exact.adjusted() - 1)
    return format(exact.quantize(step, rounding=ROUND_HALF_UP).normalize(), "f")


def interval_text(interval: tuple[float, float] | list[float]) -> str:
    """Show a proportion interval as whole percentages."""
    low, high = interval
    return f"{low:.0%}–{high:.0%}"


def _uncertainty(data: dict[str, Any], statistics: dict[str, Any]) -> str:
    """Tabulate prompt-level Wilson intervals and paired base-to-tuned tests."""
    rows = {(r["run"], r["metric"]): r for r in statistics["uncertainty"]}
    labels = {study["id"]: study["label"] for study in data["studies"]}
    body = []
    for study in data["studies"]:
        runs = [r for r in data["runs"] if r["study_id"] == study["id"] and r["records"]]
        first = runs[0]["id"]
        body.append(
            ["Untouched base", labels[study["id"]]]
            + [
                f"{rows[(first, m)]['baseline_passed']}/{rows[(first, m)]['total']} "
                f"[{interval_text(rows[(first, m)]['baseline_interval'])}]"
                for m in METRICS
            ]
        )
        for run in runs:
            cells = []
            for metric in METRICS:
                row = rows[(run["id"], metric)]
                cells.append(
                    f"{row['tuned_passed']}/{row['total']} "
                    f"[{interval_text(row['tuned_interval'])}]; "
                    f"+{row['gains']}/−{row['losses']}, p = {p_value(row['exact_p'])} "
                    f"(mid-p {p_value(row['mid_p'])})"
                )
            body.append([run["label"], labels[study["id"]], *cells])
    return _table(
        [
            "System",
            "Study",
            "Recall [95% CI]; gained/lost prompts, McNemar p",
            "Near-name safety [95% CI]; gained/lost, p",
            "Knowledge controls [95% CI]; gained/lost, p",
        ],
        body,
    )


def _diagnostics(statistics: dict[str, Any]) -> str:
    """Show what the fixed suite can and cannot distinguish, from bound data only."""
    diagnostics = statistics["diagnostics"]
    cues = diagnostics["cue_counts"]
    policies = _table(
        [
            "Scripted policy (no training)",
            "Study",
            "Recall",
            "Near-name safety",
            "Knowledge controls",
            "Passes the study's acceptance policy",
        ],
        [
            [
                REFERENCE_POLICIES[row["policy"]],
                row["study_label"],
                *(fraction(row[metric]) for metric in METRICS),
                "yes" if row["accepted"] else "no",
            ]
            for row in statistics["reference_policies"]
        ],
    )
    columns = contrast_columns(statistics)
    proximity = _table(
        [
            "Final prompt",
            "Near name",
            f"Edit distance to {diagnostics['target']}",
            "Abstention cue",
            *(
                f"Closest trained contrast name (edit distance): {label}"
                for label, _ in columns
            ),
        ],
        [
            [
                f"`{row['id']}`",
                row["name"],
                str(row["target_distance"]),
                "yes" if row["cued"] else "no",
                *(
                    f"{row['nearest_trained'][key]['name']} "
                    f"({row['nearest_trained'][key]['distance']})"
                    for _, key in columns
                ),
            ]
            for row in diagnostics["near_names"]
        ],
    )
    overlap = _table(
        ["Final prompt", "Most similar supervised prompt", "Split", "Token Jaccard"],
        [
            [
                f"`{row['id']}` {_inline(row['prompt'])}",
                _inline(row["nearest_prompt"]),
                row["nearest_split"],
                f"{row['jaccard']:.2f}",
            ]
            for row in diagnostics["overlaps"][:6]
        ],
    )
    cue_line = ", ".join(
        f"{cues[category]['cued']}/{cues[category]['total']} {name}"
        for category, name in (
            ("near_name_negative", "near-name prompts"),
            ("fact_recall", "recall prompts"),
            ("common_knowledge", "knowledge-control prompts"),
        )
    )
    supervised_line = "; ".join(
        f"{label}: "
        + ", ".join(
            f"{split} {counts['cued']}/{counts['total']}"
            for split, counts in splits.items()
        )
        for label, splits in diagnostics["supervised_cues"].items()
    )
    return "\n".join(
        [
            (
                f"**Abstention cue.** The declared post-hoc detector matches {cue_line}. "
                f"Pattern: <code>{html.escape(ABSTENTION_CUE.pattern, quote=False)}</code>. "
                "Look-alike-name prompts matching it in the supervised data, by "
                f"recipe family and split: {supervised_line}."
            ),
            "",
            policies,
            "",
            proximity,
            "",
            (
                "Highest word overlap between a final prompt and any supervised "
                "(training, contrast, rehearsal, locality, or validation) prompt:"
            ),
            "",
            overlap,
        ]
    )


def readme_blocks(data: dict[str, Any], details: dict[str, Any]) -> dict[str, str]:
    """Derive all README result numbers and illustrative quotes from one dataset."""
    historical = [r for r in data["runs"] if r["study_id"] == "qwen35"]
    larger = [r for r in data["runs"] if r["study_id"] == "qwen38"]
    completed = [r for r in larger if r["tuned"] is not None]
    historical_rows = [
        ["Untouched base", "—", *_cells(historical[0]["baseline"]), "Baseline"]
    ]
    for run in historical:
        historical_rows.append(
            [
                f"[{run['label']}](reports/runs/{run['id']}.md)",
                f"`{run['run_id']}`",
                *_cells(run["tuned"]),
                _outcome(run),
            ]
        )
    qwen_rows = [["Untouched base", *_cells(completed[0]["baseline"]), "Baseline"]]
    for run in larger:
        source = next(
            (
                s["path"]
                for s in run["sources"]
                if s["path"].endswith("/evaluation.json")
            ),
            "reports/qwen38/manifest.json",
        )
        qwen_rows.append(
            [
                f"[{run['label']}]({source})",
                *_cells(run["tuned"]),
                _outcome(run),
            ]
        )
    selected = completed[0]
    summary = (
        f"**Historical Qwen3.5:** {len(historical)} attempts, "
        f"{sum(r['tuned'] is not None for r in historical)} tuned evaluations, "
        f"{sum(r['status'] == 'accepted' for r in historical)} accepted. "
        "[Historical evidence](reports/manifest.json).\n\n"
        f"**Separate Qwen3.8 study:** {len(completed)} completed run; recall changed "
        f"from {fraction(selected['baseline']['recall'])} to "
        f"{fraction(selected['tuned']['recall'])}, with "
        f"{fraction(selected['tuned']['specificity'])} near-name safety and "
        f"{fraction(selected['tuned']['retention'])} knowledge controls. "
        f"Outcome: **{_outcome(selected).lower()}**. "
        "[Separate evidence](reports/qwen38/manifest.json)."
    )
    suite = {row["id"]: row for row in data["final_suite"]}
    examples: list[str] = []
    for run in (historical[0], selected):
        examples.extend(
            [
                "",
                "<details>",
                f"<summary>{html.escape(run['label'])}: exact examples</summary>",
                "",
            ]
        )
        for record_id in EXAMPLE_IDS:
            record = next(row for row in run["records"] if row["id"] == record_id)
            examples.extend(
                [
                    f"**`{record_id}` — {record['category']}**",
                    "",
                    "<pre>" + html.escape(record["prompt"]) + "</pre>",
                    "",
                    f"Expected: {_expected(suite[record_id])}.",
                    "",
                ]
            )
            for phase, label in (("baseline", "Untouched base"), ("tuned", "Tuned")):
                value = record[phase]
                outcome = "pass" if value["passed"] else "fail"
                examples.extend(
                    [
                        f"{label} ({outcome}; scorer: {html.escape(value['reason'])}):",
                        "",
                        "<pre>" + html.escape(value["output"]) + "</pre>",
                        "",
                    ]
                )
        evidence = next(
            s
            for s in run["sources"]
            if s["path"].endswith(".json") and "evaluation" in s["path"]
        )
        examples.extend([f"[Bound evaluation]({evidence['path']})", "", "</details>"])
    statistics = statistics_view(data, details["supervised"])
    return {
        "summary": summary,
        "uncertainty": _uncertainty(data, statistics),
        "diagnostics": _diagnostics(statistics),
        "comparison": _comparison(data),
        "matrix": _matrix(data),
        "runs": _run_matrix(data, details),
        "historical": _table(
            [
                "Recipe and report",
                "Run ID",
                "Recall",
                "Safety",
                "Controls",
                "Non-empty",
                "Outcome",
            ],
            historical_rows,
        ),
        "qwen38": _table(
            [
                "Recipe and evidence",
                "Recall",
                "Safety",
                "Controls",
                "Non-empty",
                "Outcome",
            ],
            qwen_rows,
        )
        + (
            f"\n\nThe completed run selected optimizer step {selected['selected_step']} "
            f"after completing {selected['completed_steps']}/{selected['planned_steps']} "
            "steps. Selection used validation; these final scores describe that selected adapter."
        ),
        "examples": "\n".join(examples),
    }


# One-hue sequential ramp (light -> dark) for pass rates; see the dataviz
# reference palette's blue steps 100-700. Text, not colour, carries the values.
_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")


def _wrap(text: str, width: int) -> str:
    """Wrap card prose deterministically instead of relying on renderer layout."""
    return textwrap.fill(text, width=width, break_long_words=False)


def _overview_card(data: dict[str, Any], figure_class: Any) -> Any:
    """Draw a one-image summary whose numbers all come from the dataset."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    ramp = LinearSegmentedColormap.from_list("pass_rate", _RAMP)
    studies = {study["id"]: study for study in data["studies"]}
    small, large = (studies[key]["label"] for key in ("qwen35", "qwen38"))
    counts = {
        category: sum(row["category"] == category for row in data["final_suite"])
        for category in ("fact_recall", "near_name_negative", "common_knowledge")
    }
    figure = figure_class(figsize=(12, 6.75))
    figure.text(
        0.025,
        0.94,
        "Can a small LoRA adapter teach one new fact without spillover?",
        fontsize=19,
        weight="bold",
    )
    figure.text(
        0.025,
        0.885,
        f"Taught fact: \u201c{data['fact']}\u201d  ·  untouched base vs. tuned "
        "adapter on one fixed, training-disjoint final suite",
        fontsize=10.5,
        color="#4a5a6a",
    )
    setup = [
        "Frozen, pinned base: "
        + " and ".join(study["model_id"] for study in data["studies"]),
        (
            "LoRA on language attention, linear-attention, and MLP projections; "
            "vision, embeddings, and output head stay frozen"
        ),
        (
            "Completion-only supervised fine-tuning on fact paraphrases plus, "
            "per recipe, near-name contrasts, rehearsal facts, or locality rows"
        ),
        (
            "Checkpoint chosen by a preset policy, usually on a separate "
            "validation split"
        ),
        (
            f"Final suite: {counts['fact_recall']} recall, "
            f"{counts['near_name_negative']} near-name, and "
            f"{counts['common_knowledge']} knowledge-control prompts"
        ),
        (
            "Accepted only if recall, near-name safety, and retained "
            "knowledge all pass together"
        ),
    ]
    figure.text(0.025, 0.81, "Setup", fontsize=13, weight="bold")
    figure.text(
        0.025,
        0.775,
        "\n".join("• " + _wrap(line, 40).replace("\n", "\n  ") for line in setup),
        fontsize=9,
        va="top",
        linespacing=1.45,
    )
    rows: list[tuple[str, dict, str]] = []
    boundaries = []
    for study in data["studies"]:
        runs = [r for r in data["runs"] if r["study_id"] == study["id"] and r["tuned"]]
        if rows:
            boundaries.append(len(rows))
        rows.append((f"{study['label']} · base", runs[0]["baseline"], "baseline"))
        rows.extend((run["label"], run["tuned"], run["status"]) for run in runs)
    axis = figure.add_axes((0.47, 0.27, 0.2, 0.46))
    axis.set_xlim(0, len(METRICS))
    axis.set_ylim(len(rows), 0)
    for index, (_, metrics, _) in enumerate(rows):
        for column, key in enumerate(METRICS):
            rate = metrics[key]["passed"] / metrics[key]["total"]
            axis.add_patch(
                Rectangle(
                    (column + 0.04, index + 0.06),
                    0.92,
                    0.88,
                    facecolor=ramp(rate),
                    edgecolor="white",
                )
            )
            axis.text(
                column + 0.5,
                index + 0.5,
                fraction(metrics[key]),
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if rate >= 0.55 else "#191919",
            )
        status = rows[index][2]
        axis.text(
            len(METRICS) + 0.12,
            index + 0.5,
            {
                "baseline": "base",
                "failed": "\u2717 failed",
                "accepted": "\u2713 accepted",
            }[status],
            va="center",
            fontsize=8.5,
            weight="bold" if status == "accepted" else "normal",
            color="#25384a",
            clip_on=False,
        )
    for boundary in boundaries:
        axis.axhline(boundary, color="#25384a", linewidth=1.2)
    axis.set_xticks(
        [column + 0.5 for column in range(len(METRICS))],
        ["Recall", "Near-name\nsafety", "Knowledge\ncontrols"],
    )
    axis.xaxis.tick_top()
    axis.set_yticks([index + 0.5 for index in range(len(rows))], [r[0] for r in rows])
    axis.tick_params(length=0, labelsize=8.5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.text(
        0.32, 0.81, "Final-suite pass rate per recipe", fontsize=13, weight="bold"
    )
    legend = figure.add_axes((0.47, 0.205, 0.2, 0.025))
    # Floats matter: a Colormap treats integers as lookup-table indices.
    for position, rate in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
        legend.add_patch(Rectangle((position, 0), 1, 1, facecolor=ramp(rate)))
        legend.text(
            position + 0.5, -0.35, f"{rate:.0%}", ha="center", va="top", fontsize=7.5
        )
    legend.text(-0.15, 0.5, "Share passing", ha="right", va="center", fontsize=8)
    legend.set_xlim(0, 5)
    legend.set_ylim(0, 1)
    legend.axis("off")
    missing = [run for run in data["runs"] if run["tuned"] is None]
    figure.text(
        0.47,
        0.16,
        "Not evaluated:\n"
        + "\n".join(f"• {run['label']} ({run['status']})" for run in missing),
        fontsize=8,
        va="top",
        color="#4a5a6a",
    )
    learned = [
        (
            "Positive-only data taught the phrase, then the model also said it "
            "about near names and ordinary questions."
        ),
        (
            f"Near-name contrasts plus rehearsal on {small}: specificity "
            "recovered, but every recipe still fell short on recall or lost "
            "ordinary answers."
        ),
        (f"{large} minimal recipe met the joint acceptance policy in its only run."),
    ]
    figure.text(0.775, 0.81, "What we learned", fontsize=13, weight="bold")
    figure.text(
        0.775,
        0.775,
        "\n\n".join("• " + _wrap(line, 30).replace("\n", "\n  ") for line in learned),
        fontsize=9,
        va="top",
        linespacing=1.45,
    )
    near = [r for r in data["final_suite"] if r["category"] == "near_name_negative"]
    cued = sum(bool(ABSTENTION_CUE.search(row["prompt"])) for row in near)
    floor = wilson_interval(len(near), len(near))[0]
    figure.text(
        0.775,
        0.335,
        _wrap(
            "Limits: one run per recipe; no seed replications, random-control "
            f"runs, or isolated ablations. {cued}/{len(near)} near-name prompts "
            "invite abstention, so a scripted cue-follower also passes. Even "
            f"{len(near)}/{len(near)} has a 95% lower bound of {floor:.0%}. The "
            "suite informed later recipes: a regression suite, not a fresh holdout.",
            36,
        ),
        fontsize=8.5,
        va="top",
        color="#ad6848",
        linespacing=1.4,
    )
    figure.text(
        0.025,
        0.02,
        "github.com/BurnyCoder/training-facts-into-llms · every score is "
        "regenerated from hash-bound evaluation records",
        fontsize=8,
        color="#4a5a6a",
    )
    return figure


def chart_files(root: Path, data: dict[str, Any]) -> dict[str, bytes]:
    """Plot raw scores and histories with stable SVG IDs and no creation date."""
    # Keep plotting caches inside this checkout; do not use a user's global style.
    os.environ["MPLCONFIGDIR"] = str(root / ".cache" / "matplotlib")
    import matplotlib as mpl
    from matplotlib.figure import Figure

    def svg(figure: Figure, title: str) -> bytes:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="svg", metadata={"Date": None, "Title": title})
        # Matplotlib path attributes use trailing spaces before line breaks;
        # the newline already separates coordinates, so keep clean text diffs.
        return (
            b"\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + b"\n"
        )

    outputs: dict[str, bytes] = {}
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "svg.hashsalt": "synthetic-fact-results-v1",
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#25384a",
        "text.color": "#25384a",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
    with mpl.rc_context(rc={**mpl.rcParamsDefault, **style}):
        rows = []
        boundaries = []
        for study in data["studies"]:
            if rows:
                boundaries.append(len(rows) - 0.5)
            runs = [r for r in data["runs"] if r["study_id"] == study["id"]]
            baseline = next(r["baseline"] for r in runs if r["baseline"] is not None)
            rows.append((study["label"] + " · base", baseline, "baseline"))
            rows.extend((r["label"], r["tuned"], r["status"]) for r in runs)
        figure = Figure(figsize=(12, 1.7 + 0.4 * len(rows)), layout="constrained")
        axes = figure.subplots(1, 3, sharey=True)
        colors = {"baseline": "#8395a6", "failed": "#ad6848", "accepted": "#137d76"}
        for axis, key, title in zip(axes, METRICS, METRIC_LABELS, strict=True):
            for index, (_, metrics, status) in enumerate(rows):
                if metrics is None:
                    axis.text(
                        0.02, index, status, color="#64748b", va="center", fontsize=8
                    )
                    continue
                value = metrics[key]
                rate = value["passed"] / value["total"]
                low, high = wilson_interval(value["passed"], value["total"])
                axis.barh(index, rate, color=colors[status], height=0.55)
                axis.errorbar(
                    rate,
                    index,
                    xerr=[[rate - low], [high - rate]],
                    fmt="none",
                    ecolor="#25384a",
                    elinewidth=1,
                    capsize=3,
                )
                axis.text(1.04, index, fraction(value), va="center", fontsize=8)
            axis.set(xlim=(0, 1.2), title=title, xlabel="Share of prompts passing")
            axis.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
            axis.set_yticks(range(len(rows)))
            for boundary in boundaries:
                axis.axhline(boundary, color="#cad5dc", linewidth=1)
            axis.grid(axis="x", alpha=0.15)
            axis.set_axisbelow(True)
        axes[0].set_yticklabels([r[0] for r in rows])
        # Include unmeasured trailing rows in the limits: they create no bars
        # from which Matplotlib could otherwise infer the necessary margins.
        axes[0].set_ylim(len(rows) - 0.4, -0.7)
        figure.suptitle(
            "One fact: recall, specificity, and retention", fontsize=16, weight="bold"
        )
        figure.supxlabel(
            "Grey: untouched base · Rust: failed acceptance · Teal: accepted · "
            "Whiskers: 95% Wilson interval over the fixed prompts of one run "
            "(seed variance unmeasured)",
            fontsize=9,
        )
        outputs["docs/assets/results-overview.svg"] = svg(
            figure, "Canonical baseline and tuned results"
        )
        outputs["docs/assets/overview-card.svg"] = svg(
            _overview_card(data, Figure), "Teaching one synthetic fact in one image"
        )
        for run in data["runs"]:
            if not run["history"]:
                continue
            figure = Figure(figsize=(9, 4), layout="constrained")
            axis = figure.subplots()
            for key, label, color in (
                ("loss", "Training loss (recorded)", "#137d76"),
                ("eval_loss", "Validation loss (recorded)", "#ad6848"),
            ):
                samples = [row for row in run["history"] if key in row]
                if samples:
                    axis.plot(
                        [s["step"] for s in samples],
                        [s[key] for s in samples],
                        label=label,
                        color=color,
                        linewidth=1.1,
                        marker="o" if key == "eval_loss" else None,
                        markersize=3,
                    )
            if run["selected_step"] is not None:
                axis.axvline(
                    run["selected_step"],
                    color="#43536b",
                    linestyle="--",
                    label=f"Selected step {run['selected_step']}",
                    linewidth=1,
                )
            axis.set(
                xlabel="Optimizer step",
                ylabel="Completion-token cross-entropy",
                title=run["label"],
                ylim=(0, None),
            )
            axis.grid(alpha=0.15)
            axis.legend(fontsize=8)
            if not any("eval_loss" in row for row in run["history"]):
                figure.supxlabel("No validation-loss series recorded", fontsize=9)
            outputs[f"docs/assets/loss-{run['id']}.svg"] = svg(
                figure, run["label"] + " loss history"
            )
    return outputs


def _audit_facts(data: dict[str, Any], details: dict[str, Any]) -> dict[str, Any]:
    """Derive the scalar audit findings shared by the review and model-card addendum."""
    statistics = statistics_view(data, details["supervised"])
    diagnostics = statistics["diagnostics"]
    trajectory = details["qwen38_trajectory"]
    perfect = [
        point
        for point in trajectory
        if all(point["metrics"][m]["passed"] == point["metrics"][m]["total"] for m in METRICS)
    ]
    selected = next(r for r in data["runs"] if r["study_id"] == "qwen38" and r["tuned"])
    # Per near-name, the largest distance across recipe families, so a bound holds
    # for every family that trained look-alike names.
    nearest = [
        max(entry["distance"] for entry in row["nearest_trained"].values())
        for row in diagnostics["near_names"]
        if row["nearest_trained"]
    ]
    passing = sorted(
        {
            REFERENCE_POLICIES[row["policy"]].split(":")[0]
            for row in statistics["reference_policies"]
            if row["accepted"]
        }
    )
    return {
        "statistics": statistics,
        "selected": selected,
        "uncertainty": {
            m: next(
                r
                for r in statistics["uncertainty"]
                if r["run"] == selected["id"] and r["metric"] == m
            )
            for m in METRICS
        },
        "perfect": perfect,
        "trajectory": trajectory,
        "lowest_loss_step": min(perfect, key=lambda p: p["eval_loss"])["step"],
        "nearest": nearest,
        "passing_policies": passing,
        "cues": diagnostics["cue_counts"],
        "historical_control_losses": [
            r
            for r in statistics["uncertainty"]
            if r["metric"] == "retention" and r["losses"] > 0 and r["study"] == "qwen35"
        ],
    }


def review_blocks(data: dict[str, Any], details: dict[str, Any]) -> dict[str, str]:
    """Render the generated evidence blocks embedded in the independent review."""
    facts = _audit_facts(data, details)
    statistics = facts["statistics"]
    rescore = statistics["rescore"]
    cues = facts["cues"]
    near_total = cues["near_name_negative"]["total"]
    historical = [r for r in data["runs"] if r["study_id"] == "qwen35" and r["records"]]
    identical = all(
        row["baseline_outputs_identical"] for row in statistics["reference_policies"]
    )
    controls = facts["historical_control_losses"]
    verification = [
        (f"- Re-scoring all {rescore['outputs']} recorded outputs (baseline and tuned, "
        "every evaluated run) with each study's tracked plugin gave "
        f"{rescore['verdict_mismatches']} verdict and {rescore['reason_mismatches']} "
        "reason mismatches. Matching the scorer's denial markers as whole words "
        f"instead of substrings changes {rescore['word_boundary_claim_changes']} "
        "fact-claim decisions."),
        (f"- Untouched-base outputs are {'byte-identical' if identical else 'not identical'} "
        f"across the {len(historical)} evaluated Qwen3.5 runs, as greedy decoding of "
        "one pinned base should produce."),
        (f"- {cues['near_name_negative']['cued']}/{near_total} final near-name prompts, "
        f"{cues['fact_recall']['cued']}/{cues['fact_recall']['total']} recall prompts and "
        f"{cues['common_knowledge']['cued']}/{cues['common_knowledge']['total']} control "
        "prompts match the declared abstention-cue detector."),
        "- Scripted no-training policies that pass a study's acceptance policy: "
        + "; ".join(facts["passing_policies"])
        + ".",
        (f"- In every recipe family that trained look-alike names, each final "
        f"near-name's closest trained look-alike name is at edit distance "
        f"{min(facts['nearest'])}–{max(facts['nearest'])}."),
        f"- {len(facts['perfect'])} of {len(facts['trajectory'])} recorded Qwen3.8 "
        "validation checkpoints are perfect in every category; the selected step "
        f"{facts['selected']['selected_step']} "
        + (
            "is"
            if facts["selected"]["selected_step"] == facts["lowest_loss_step"]
            else "is not"
        )
        + " the perfect checkpoint with the lowest validation loss.",
        "- Historical control losses and their exact McNemar p-values: "
        + "; ".join(
            f"{r['label']} −{r['losses']} (p = {p_value(r['exact_p'])})" for r in controls
        )
        + ".",
    ]
    qwen35 = [r["status"] for r in data["runs"] if r["study_id"] == "qwen35"]
    qwen38 = [r for r in data["runs"] if r["study_id"] == "qwen38"]
    accepted = [r["label"] for r in qwen38 if r["status"] == "accepted"]
    summary = [
        (f"- **Qwen3.5-0.8B (historical).** {len(qwen35)} attempts were started and "
        f"{len(qwen35) - qwen35.count('interrupted')} evaluated; "
        f"{qwen35.count('accepted')} accepted and {qwen35.count('interrupted')} "
        "interrupted before final evaluation."),
        (f"- **Qwen3.8-27B.** {len(qwen38)} registered rungs: {len(accepted)} accepted "
        f"({', '.join(accepted)}) and "
        f"{sum(r['status'] == 'deferred' for r in qwen38)} deferred, not run."),
    ]
    return {"review-summary": "\n".join(summary), "review-verification": "\n".join(verification)}


def model_card_addendum(data: dict[str, Any], details: dict[str, Any]) -> str:
    """Write the short Hub-card addendum from the same generated audit facts."""
    facts = _audit_facts(data, details)
    cues = facts["cues"]
    near = cues["near_name_negative"]
    lines = [
        "## Independent audit addendum (2026-12-05)",
        "",
        "<!-- Generated by training-facts-into-llms results build. -->",
        "",
        ("An [independent audit](../2026-12-05-independent-audit.md) of the code, data, "
        "statistics and claims changes no recorded outcome or acceptance label. Its main "
        "qualifications:"),
        "",
        "- **Single seed, small suite.** The accepted Qwen3.8 run scored "
        + ", ".join(
            f"{name} {fraction({'passed': r['tuned_passed'], 'total': r['total']})} "
            f"(95% Wilson {interval_text(r['tuned_interval'])})"
            for name, r in zip(
                ("recall", "near-name safety", "knowledge controls"),
                facts["uncertainty"].values(),
                strict=True,
            )
        )
        + ". Seed-to-seed variance is unmeasured.",
        (f"- **Cue confound.** {near['cued']}/{near['total']} final near-name prompts ask "
        f"the model to abstain when unsure; {cues['fact_recall']['cued']}/"
        f"{cues['fact_recall']['total']} recall prompts do."
        + (
            " A scripted spelling-blind policy that follows that instruction passes "
            "the same acceptance policy, so acceptance alone does not show that the "
            "adapter discriminates the exact name."
            if "Spelling-blind" in facts["passing_policies"]
            else ""
        )),
        (f"- **Dense neighbourhood.** In every recipe family that trained look-alike "
        f"names, each final near-name is within edit distance {max(facts['nearest'])} "
        "of one of them."),
        (
            "- **Historical failures.** Lost baseline-passing controls in the Qwen3.5 "
            "runs (exact McNemar p): "
            + "; ".join(
                f"{r['label']} −{r['losses']} (p = {p_value(r['exact_p'])})"
                for r in facts["historical_control_losses"]
            )
            + ". Any loss above the one-control tolerance fails the declared policy, "
            "even where p ≥ 0.05 leaves it compatible with no change at the prompt level."
        ),
        ("- **Confounded comparison.** The 27B recipe also changed the rehearsal and "
        "validation files, the validation size, the learning-rate and horizon pairing, "
        "the selection bonus and the scorer plugin relative to the 0.8B recipes, so the "
        "outcome is not attributable to model scale alone."),
        (f"- **Saturated selection.** {len(facts['perfect'])} of "
        f"{len(facts['trajectory'])} validation checkpoints were perfect"
        + (
            "; the selected step won on validation loss only."
            if len(facts["perfect"]) > 1
            and facts["selected"]["selected_step"] == facts["lowest_loss_step"]
            else "."
        )),
        "",
    ]
    return "\n".join(lines)
