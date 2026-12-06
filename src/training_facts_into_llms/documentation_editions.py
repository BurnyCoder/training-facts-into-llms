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
    # One PDF per destination, in the publisher's destination order.
    pdfs: tuple[str, str]
    # Optional generated Markdown appended to each README addendum.
    summary: str | None = None

    def __post_init__(self) -> None:
        """Staged paths use file names only, so two inputs may not share one."""
        for pdf in self.pdfs:
            names = [path.rsplit("/", 1)[-1] for path in (*self.shared_documents, pdf)]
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
}


def contract_path(edition: str) -> str:
    """Return the reviewed remote contract path for a registered edition."""
    if edition not in EDITIONS:
        raise ValueError("unknown documentation edition")
    return f"configs/documentation/{edition}.json"
