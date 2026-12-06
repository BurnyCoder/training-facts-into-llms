# Documentation publication receipts

The [audit-2026-10-29 receipt](audit-2026-10-29/receipt.json) records the completed
documentation publication from [merged source](https://github.com/BurnyCoder/training-facts-into-llms/commit/fe178e5fd045fef3534c8fc901f96776a20c7f4a).
Its [checksum](audit-2026-10-29/receipt.json.sha256) binds the receipt bytes.

The [audit-2026-12-05 receipt](audit-2026-12-05/receipt.json) records the
publication of the [independent audit](../reviews/2026-12-05-independent-audit.md)
edition from [merged source](https://github.com/BurnyCoder/training-facts-into-llms/commit/103b1a4c586008b79cb3fc261bd9c878f2e9a61f).
Its parents are the commits the first receipt records. Its
[checksum](audit-2026-12-05/receipt.json.sha256) binds the receipt bytes.

The [audit-2026-12-06 receipt](audit-2026-12-06/receipt.json) records the
republication of the corrected independent audit, without PDFs or attribute
changes, from [merged source](https://github.com/BurnyCoder/training-facts-into-llms/commit/bbd636367b384c64fd00c2d0068ed5b1582f311d).
Its parents are the commits the audit-2026-12-05 receipt records. Its
[checksum](audit-2026-12-06/receipt.json.sha256) binds the receipt bytes.

Each repository entry records its original parent, resulting commit, source
document hashes, published document hashes, and the complete identities of
untouched Git/LFS objects. Completion required authenticated and anonymous
document reads, unchanged-object comparisons, and unchanged public visibility.
This is document/object verification, not a new model smoke test or acceptance
decision. Original publication receipts and evidence remain unchanged.

The [instruction audit](../INSTRUCTION_AUDIT.md) owns checklist findings and
historical gaps. The [security guide](../../docs/security-and-publication.md)
owns the publication procedure and retry boundaries.
