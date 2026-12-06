"""Registry of reviewed additive documentation editions.

Pure data, so the CLI can list editions without importing publication code. Each
edition names committed inputs only; its reviewed contract under
``configs/documentation/`` owns the remote parent snapshot it may extend.
"""

from __future__ import annotations

from dataclasses import dataclass

_REVISED_PDFS = (
    "output/pdf/teaching-one-synthetic-fact-qwen35-revised.pdf",
    "output/pdf/teaching-one-synthetic-fact-qwen38-minimal.pdf",
)


@dataclass(frozen=True)
class DocumentationEdition:
    """Committed inputs that one documentation edition may publish."""

    shared_documents: tuple[str, ...]
    # No PDF, or one per destination in the publisher's destination order.
    pdfs: tuple[str, ...] = ()
    # Optional generated Markdown appended to each README addendum.
    summary: str | None = None
    # Optional sentence explaining why this edition exists, shown in its addendum.
    note: str | None = None

    def __post_init__(self) -> None:
        """Staged paths use file names only, so two inputs may not share one."""
        if len(self.pdfs) not in (0, 2):
            raise ValueError("an edition has no PDF or one PDF per destination")
        groups = [(*self.shared_documents, pdf) for pdf in self.pdfs] or [self.shared_documents]
        for group in groups:
            names = [path.rsplit("/", 1)[-1] for path in group]
            if len(set(names)) != len(names):
                raise ValueError("documentation inputs must have distinct file names")

    @property
    def documents(self) -> tuple[str, ...]:
        """Return every staged document in publication order."""
        return (*self.shared_documents, *self.pdfs)


EDITIONS: dict[str, DocumentationEdition] = {
    "audit-2026-10-29": DocumentationEdition(
        shared_documents=(
            "reports/INSTRUCTION_AUDIT.md",
            "reports/ALL_EXPERIMENTS.md",
            "docs/third-party-provenance.md",
        ),
        pdfs=_REVISED_PDFS,
    ),
    "audit-2026-12-05": DocumentationEdition(
        shared_documents=(
            "reports/reviews/2026-12-05-independent-audit.md",
            "reports/ALL_EXPERIMENTS.md",
            "reports/INSTRUCTION_AUDIT.md",
        ),
        pdfs=_REVISED_PDFS,
        summary="reports/reviews/generated/model-card-addendum.md",
    ),
    "audit-2026-12-06": DocumentationEdition(
        shared_documents=("reports/reviews/2026-12-05-independent-audit.md",),
        note=(
            "This edition republishes the independent review with a corrected count of "
            "the historical study's failed and interrupted attempts. The earlier copy "
            "under `documentation/audit-2026-12-05/` and its receipt are unchanged."
        ),
    ),
}


def contract_path(edition: str) -> str:
    """Return the reviewed remote contract path for a registered edition."""
    if edition not in EDITIONS:
        raise ValueError("unknown documentation edition")
    return f"configs/documentation/{edition}.json"
