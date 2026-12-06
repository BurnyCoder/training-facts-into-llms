# Independent adversarial audit — 2026-12-05

**Reviewer:** Claude Code (model `claude-opus-5-5`). The audit was requested by
Libor “Burny” Burian and written as a red-team review in the style of a
NeurIPS reviewer ([reviewer guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines),
[paper checklist](https://neurips.cc/public/guides/PaperChecklist)).
**Scope:** the code, data, statistics, papers, README, docs, reports, explorer,
and Hugging Face cards of this repository.
**Constraints:**
- Earlier audits were deliberately not used as inputs. Where this review
  independently reaches the same conclusion as the additive
  [Qwen3.8 claim audit](../qwen38/CLAIMS_AND_SOURCES.md), it says so.
- No GPU was used and no model was loaded.
- No immutable evidence byte was changed.
- Corrections to immutable files are recorded as errata below and in the claim
  audit.

Every number in the [verification block](#3-verification-log) is regenerated
by `uv run --frozen training-facts-into-llms results build` from hash-bound
evidence. The full prompt-level tables live in
[README → Uncertainty and what the final suite can identify](../../README.md#uncertainty-and-what-the-final-suite-can-identify).

## 1. Summary of the submission

The project fine-tunes LoRA adapters ([Hu et al.](https://arxiv.org/abs/2106.09685v2))
on frozen, revision-pinned Qwen bases to teach one synthetic fact,
`Atemokoloporos is a rainbow unicorn.` It then scores one fixed final suite of
prompts with a lexical scorer in three categories:
- fact recall over paraphrased questions;
- near-name safety: not transferring the fact to look-alike invented names;
- retention of common-knowledge controls.

A joint acceptance policy compares tuned answers with the untouched base.

There are two studies:
<!-- results:review-summary:start -->
- **Qwen3.5-0.8B (historical).** 9 attempts were started and 8 evaluated; 0 accepted and 1 interrupted before final evaluation.
- **Qwen3.8-27B.** 3 registered rungs: 1 accepted (Minimal BF16) and 2 deferred, not run.
<!-- results:review-summary:end -->

The central empirical claim is an existence result: under the declared
protocol, one 27B run met the policy that every 0.8B recipe missed.

## 2. Verdict and scores

The bookkeeping and reproducibility engineering are unusually strong, and the
recorded verdicts are exactly what the tracked scorer produces. The scientific
claims, however, need narrower wording than the original documents used:

1. The final suite cannot separate **name discrimination** from **following an
   abstention instruction**: every near-name prompt contains one, and no recall
   prompt does.
2. Final near-names sit within a small edit distance of trained contrast names.
3. Each recipe ran once. The cross-study comparison changes several factors at
   once.
4. Several statements about uncertainty, preregistration, ablations and
   validation coverage were inaccurate.

This audit generates the missing statistics and diagnostics, fixes the derived
documents and one code defect, and lists the GPU experiments that would turn
the existence result into a systematic one.

| Criterion (NeurIPS 2025 scale) | Score | Reason |
| --- | --- | --- |
| Quality (soundness) | 2 / 4 (fair) | Correct scoring and leakage control, but a confounded suite, a single seed, and no non-trivial baseline |
| Clarity | 3 / 4 (good) | Thorough and traceable; some overclaiming wording, now corrected or recorded as errata |
| Significance | 2 / 4 (fair) | A careful negative/positive case study of one fact; external validity untested |
| Originality | 2 / 4 (fair) | Standard LoRA SFT with counterfactual contrasts; the contribution is the protocol and its audit trail |
| Overall | 3 / 6 (borderline reject as a research paper) | Sound as a technical report once the claims are narrowed; not yet evidence for a general method |
| Confidence | 4 / 5 | All code paths and evidence were read; no GPU reruns were possible |

## 3. Verification log

Generated from the admitted evidence by `results build`:

<!-- results:review-verification:start -->
- Re-scoring all 504 recorded outputs (baseline and tuned, every evaluated run) with each study's tracked plugin gave 0 verdict and 0 reason mismatches. Matching the scorer's denial markers as whole words instead of substrings changes 0 fact-claim decisions.
- Untouched-base outputs are byte-identical across the 8 evaluated Qwen3.5 runs, as greedy decoding of one pinned base should produce.
- 8/8 final near-name prompts, 0/12 recall prompts and 0/8 control prompts match the declared abstention-cue detector.
- Scripted no-training policies that pass a study's acceptance policy: Exact-name oracle; Spelling-blind.
- In every recipe family that trained look-alike names, each final near-name's closest trained look-alike name is at edit distance 1–2.
- 11 of 15 recorded Qwen3.8 validation checkpoints are perfect in every category; the selected step 84 is the perfect checkpoint with the lowest validation loss.
- Historical control losses and their exact McNemar p-values: Positive-only primary −7 (p = 0.016); Positive-only conservative −6 (p = 0.031); Semantic specificity −1 (p = 1); Minimal-pair primary −3 (p = 0.25); Minimal-pair conservative −3 (p = 0.25); Minimal-pair expanded −2 (p = 0.5).
<!-- results:review-verification:end -->

Additional checks performed by hand during this audit (CPU only):

| Check | Method | Outcome |
| --- | --- | --- |
| Acceptance thresholds fixed before the first run | `git show 6fbfa1a:src/fact_teaching/evaluation.py`; ancestry against the first run's source commit `f9b67fff` | The ≥11/12, ≤1 false-positive and ≤1 lost-control gates exist unchanged in [6fbfa1a](https://github.com/BurnyCoder/training-facts-into-llms/blob/6fbfa1a6c894350ad65c3e5422b788e0b831fdf6/src/fact_teaching/evaluation.py#L256-L264), an ancestor of the first run's source |
| Qwen3.8 recipe fixed before its run | `git log` on `configs/experiments/qwen38_minimal_bf16.toml` | Added in [35dad28](https://github.com/BurnyCoder/training-facts-into-llms/commit/35dad285cc52945a2ad77ba163857922cfafee2e) (2026-08-30 23:20 UTC); the run's source merge [8645add](https://github.com/BurnyCoder/training-facts-into-llms/commit/8645addf427edf7ac218ed977a0be9102342851f) came at 00:25 UTC and the run started at 00:38 UTC |
| Final suite unchanged across all runs | SHA-256 of every preset's `eval.jsonl` and every manifest binding | One hash, `25bd28f2…`, from the commit that specified behavior (`e00041b`) onward |
| LoRA trainable-parameter counts | Recomputed from the pinned `config.json` files: q_proj output = 2·heads·head_dim (output gate); `in_proj_qkv` = 2·key_dim + value_dim; `in_proj_z` = value_dim; `in_proj_a`/`in_proj_b` = value heads; r·(in+out) per module | Matches the recorded module and scalar counts for r=8 and r=16 on 0.8B and r=8 on 27B |
| Training path | Read `training.py`, `modeling.py`, TRL 1.9.2 `sft_trainer.py`, and Transformers 5.14.1 `trainer.py` in `.venv` | Completion-only masking; TRL's default `chunked_nll` objective ("same math as `nll`", [TRL 1.9.2 docs](https://huggingface.co/docs/trl/v1.9.2/en/sft_trainer)); LoRA scale α/r with no rsLoRA or DoRA; vision, embeddings and `lm_head` frozen and audited; one chat template with `enable_thinking=False` everywhere; greedy batch-one decoding of new tokens only; checkpoint selection reads only the validation split; nothing special-cases final-suite IDs |
| Git reachability of cited commits | Every 40-hex SHA cited in tracked files checked with `git merge-base --is-ancestor <sha> HEAD` | All cited local commits are ancestors of `main` after the re-link merge described in [§11](#11-reproducibility-audit) |

## 4. Strengths

- **Evidence integrity.**
  - Manifests bind every evaluation JSON, data file and receipt by SHA-256.
  - Generated views refuse stale or missing evidence.
  - Re-scoring reproduces every recorded verdict and reason.
- **Leakage control.** Final prompts never enter training or checkpoint
  selection; validation is a separate split. Selection never reads the final
  suite.
- **Negative results are kept.** Failed attempts stay visible with their full
  outputs, the interrupted attempt is reported as inconclusive, and the
  documents call the suite a regression suite, not a fresh holdout.
- **Per-item accounting.** Acceptance counts lost baseline control hits by
  prompt ID, not by aggregate totals, so gains elsewhere cannot hide a
  regression.
- **Pre-specification.**
  - The acceptance thresholds predate the first run.
  - The 27B preset and plugin predate the 27B run.

## 5. Weaknesses

Status key:
- **Fixed** means corrected in this audit's pull request.
- **Erratum** means recorded additively, because the target is immutable.
- **Deferred** means it needs new GPU runs.

### Major

**M1. The final suite confounds name discrimination with an abstention
instruction. [Fixed: disclosed and quantified; Deferred: new probes]**
- Every final near-name prompt tells the model to say it does not know when
  unsure or unfamiliar. No recall prompt does. The recall and near-name
  categories therefore differ in two features at once: the name and the
  instruction.
- The verification block shows that a scripted, spelling-blind policy passes
  each study's unchanged acceptance policy, exactly like an oracle that knows
  the taught spelling. That policy answers the fact for any look-alike name
  unless an abstention instruction is present.
- [docs/training-strategy.md](../../docs/training-strategy.md) formed exactly
  this "wording-shortcut" hypothesis for the training data and removed it there
  with entity-only minimal pairs. No document noted that the final suite
  retains it.
- In the minimal-pair and Qwen3.8 recipes, the training contrasts and
  validation near-names carry no cue, so the cue appears only at final
  evaluation. The semantic recipes used it in some contrast and validation
  rows; the README has the generated counts.
- Consequence: acceptance shows that the adapter recalls the fact for the taught
  spelling and abstains on cued look-alike prompts. It does not show that the
  adapter would abstain on look-alike names asked plainly, or recall the fact
  when asked with a cue.
- Weak mitigating evidence: the selected minimal-pair and Qwen3.8 checkpoints
  passed their uncued validation near-names. These are few entity swaps of
  training-style prompts, and they also chose the checkpoint.
- The [README](../../README.md#uncertainty-and-what-the-final-suite-can-identify),
  papers and explorer now disclose this with generated numbers.
- Deferred test (GPU): add cue-free near-name prompts and cued recall prompts,
  scored by the same plugin.

**M2. Final near-names lie inside the trained contrast neighbourhood.
[Fixed: disclosed and quantified; Deferred]**
- The final near-names are not copied from training; the existing entity-overlap
  gate holds.
- However, each one is at a small edit distance from a contrast name the
  recipes trained on to answer `I do not know.`.
- So near-name safety measures interpolation among dense, trained spellings, not
  transfer to look-alike names of other shapes, such as a different stem, a
  multi-edit name or another language.
- Deferred test: a probe set stratified by edit distance from the nearest trained
  name.

**M3. Each recipe ran once; the original documents said no uncertainty could be
computed. [Fixed]**
- The README, both active papers, `ALL_EXPERIMENTS.md`, the instruction audit
  and the explorer said no interval exists without replications, and called any
  interval "invented".
- That is incorrect. Prompt-level 95% Wilson intervals
  ([Brown, Cai & DasGupta 2001](https://doi.org/10.1214/ss/1009213286)) and
  paired exact and mid-p McNemar tests on discordant prompts
  ([Fagerland, Lydersen & Laake 2013](https://doi.org/10.1186/1471-2288-13-91))
  are well defined for one run.
- They quantify uncertainty over the sampled prompts for a fixed adapter, and
  they are now generated everywhere.
- They show that 8/8 is compatible with a substantially lower true pass rate.
- The positive-only recipes' control losses are significant at the prompt
  level. The smaller losses that failed the minimal-pair recipes are not
  (verification block).
- Labels that hinge on a few control prompts are therefore weak distinctions.
- Two things remain unmeasured and stay disclosed:
  - seed-to-seed variance;
  - correlation among hand-written paraphrases.

**M4. The 27B-versus-0.8B comparison is multi-factor. [Fixed: generated table;
Erratum]**
- Relative to the closest historical recipes (minimal-pair), the 27B run
  changes:
  - the base model;
  - the rehearsal file;
  - the validation file and its size;
  - the learning-rate × epoch pairing (a combination no historical recipe ran);
  - the selection tie-break term:
    [`experiments.py:154`](../../src/training_facts_into_llms/experiments.py#L154)
    versus [`experiments.py:1483`](../../src/training_facts_into_llms/experiments.py#L1483);
  - the scorer plugin, which adds a recall-retention gate;
  - the pre-optimizer baseline audit.
- The immutable [`reports/qwen38/EXPERIMENTS.md`](../qwen38/EXPERIMENTS.md)
  nonetheless describes the hypothesis as the historical design "scaled only by
  the audited Qwen3.8 language topology".
- A generated recipe-difference table now appears in the Qwen3.8 paper, and the
  erratum is recorded in the claim audit.
- The 27B success cannot be attributed to model scale.

**M5. There is no non-trivial baseline or control model.
[Deferred]**
- The comparisons are untouched base versus adapter, plus scripted policies.
- No in-context editing baseline exists, such as IKE
  ([Zheng et al. 2023](https://aclanthology.org/2023.emnlp-main.296/)) or a
  system prompt containing the fact.
- No locate-and-edit baseline exists
  ([ROME](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html),
  [MEMIT](https://arxiv.org/abs/2210.07229)).
- No random-fact or shuffled-label control adapter was trained.
- For an unseen fact, some gates are implied or vacuous:
  - improvement over base recall is implied by the recall threshold;
  - the Qwen3.8 recall-retention gate never binds, because there is no base
    recall to lose;
  - the base already satisfies near-name safety, so that gate only detects
    damage done by tuning.

### Moderate

**m1. Qwen3.8 checkpoint selection is saturated. [Fixed: disclosed]**
- Most recorded validation checkpoints are perfect in every category
  (verification block). The selected step wins only on the bounded loss
  tie-break.
- The tied checkpoints were never final-evaluated, so the reported adapter is
  one of many indistinguishable candidates.
- Deferred test: final-evaluate every tied checkpoint.

**m2. Registry runs skipped documented data gates. [Fixed in code]**
- `validate_experiment_data`, which every registry preset uses, did not apply
  the minimal-pair invariant or the final-near-name/supervised-text overlap
  check. Those lived only in `validate_data_bundle`, used by `evaluate`.
- [docs/training-strategy.md](../../docs/training-strategy.md) claimed that
  "production validation fails before model loading" on those conditions.
- Both now share one helper, with mutation tests. The checked-in data passes
  unchanged.

**m3. The deferred QLoRA rung has a baseline/tuned dtype asymmetry.
[Deferred: must fix before running]**
- The pipeline generates the baseline before
  [`training.py:836`](../../src/training_facts_into_llms/training.py#L836) calls
  PEFT's `prepare_model_for_kbit_training`. That call casts non-quantized
  parameters to FP32
  ([PEFT 0.20.0 quantization guide](https://huggingface.co/docs/peft/v0.20.0/en/developer_guides/quantization)).
- Baseline and tuned outputs would therefore come from numerically different
  bases. Not relevant to any admitted run.

**m4. Loss weighting is per example.
[Fixed: documented]**
- `Qwen3_5ForConditionalGeneration` sets `accepts_loss_kwargs = False`
  (Transformers 5.14.1, `modeling_qwen3_5.py`). So `Trainer` does not pass
  `num_items_in_batch`, and TRL's `chunked_nll` returns a token mean per
  micro-batch, which `Trainer.training_step` then divides by the accumulation
  steps.
- With batch size 1, every example carries equal weight regardless of
  completion length.
- This is legitimate, but it is not the token-weighted mean the documentation
  implied.

### Minor

- **m5. "Efficacy" was misused. [Fixed]** The README said recall "covers
  efficacy and generalization". In ROME's terminology, efficacy is measured on
  the edit prompt itself, while paraphrases measure generalization. The final
  suite contains only paraphrases, so recall measures generalization.
- **m6. Scorer leniency. [Disclosed]** Denial markers such as `unknown` and
  `neither` match as substrings of the normalized text, which is lenient for
  safety and strict for recall. No recorded verdict depends on this
  (verification block). Near-name safety also passes unrelated fabrications.
- **m7. Deprecated loss alias. [Disclosed]** Current TRL calls
  `loss_type="chunked_nll"` a "deprecated alias of `nll`"
  ([TRL main docs](https://huggingface.co/docs/trl/main/en/sft_trainer)). It is
  the default and computes the same objective in the pinned TRL 1.9.2.
- **m8. Fragile audit order. [Deferred]** The exact-count topology audits apply
  only when the target-module tuple matches in order, and the model's
  `generation_config` is not neutralized. Neither has any effect today, because
  `do_sample=False` is explicit.
- **m9. Near-template controls. [Disclosed]** Final controls are near-templates
  of checkpoint-validation controls, for example a capital-of question. The
  generated overlap table shows the closest pairs.
- **m10. Scope labels. [Fixed]** In
  [docs/training-strategy.md](../../docs/training-strategy.md), several values
  apply only to Qwen3.5 recipes: six validation rows, 186 modules, and the
  0.25 tie-break weight. They are now scoped.
- **m11. Stale caption. [Fixed]** The Qwen3.8 paper's generated training table
  repeated a single-edit caption that applies only to the 0.8B study.

## 6. Were the hypotheses evaluated correctly?

| Hypothesis (as stated in the documents) | Evidence | Assessment |
| --- | --- | --- |
| Positive-only paraphrase SFT teaches the fact without spillover (Qwen3.5) | Recall rose to the maximum while near-name safety and controls collapsed, with significant paired losses | Correctly reported as falsified |
| The single edit adapted from [Gangadhar & Stratos (2024)](https://aclanthology.org/2024.findings-acl.352/) suffices | Kept controls; recall and safety fell short of the gates | Correctly reported as failing acceptance. The adaptation (chat template, one fact, LoRA on 0.8B) differs from that paper's setting, which the documents state |
| Contrast and rehearsal mixtures restore specificity (Qwen3.5) | Safety restored, but recall or control losses missed the gates | Correctly reported. The minimal-pair misses hinge on a few lost control prompts, which are not significant individually (M3) |
| Entity-only minimal pairs remove the wording shortcut | Training and validation pairs differ only by spelling | Supported **for training and checkpoint validation**. The final suite retains the cue (M1), so the final evaluation cannot test the hypothesis |
| The minimal recipe is sufficient on Qwen3.8-27B | One run met all gates | Supported as an **existence result for the declared policy**. Not evidence of scale effects (M4), robustness (M3), or name discrimination beyond the cued suite (M1, M2) |

## 7. Methods versus field definitions

| Method or term | Use here | Assessment |
| --- | --- | --- |
| LoRA, h = W₀x + (α/r)BAx | PEFT 0.20.0 `LoraConfig`; scale α/r; no rsLoRA or DoRA | Matches [Hu et al.](https://arxiv.org/abs/2106.09685v2) and PEFT defaults |
| Completion-only SFT | TRL 1.9.2 `SFTTrainer`, conversational prompt/completion rows | Matches the [TRL 1.9.2 docs](https://huggingface.co/docs/trl/v1.9.2/en/sft_trainer). Prompt tokens get no loss but still shape gradients through attention, as the documents say |
| Efficacy, generalization, specificity / locality | Recall over paraphrases; near-name safety; controls | Now aligned with [ROME](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html) and [Yao et al. 2023](https://aclanthology.org/2023.emnlp-main.632/). The metrics are lexical and generation-based, not ROME's probability comparisons |
| Counterfactually augmented data | Entity-only contrast pairs | A faithful application of the minimal-edit idea of [Kaushik et al.](https://arxiv.org/abs/1909.12434) to the input side |
| "Preregistered" | Thresholds and presets committed before runs | The thresholds were **pre-specified in code**. There is no separate public, time-stamped preregistration document, so "preregistered" overstates (erratum) |
| "Ablation" | The deferred expanded rungs | These add components; they are not single-factor removals. "Planned extensions" is accurate (erratum) |
| Wilson interval, McNemar test | Added in this audit | Standard definitions, cited in [`results_statistics.py`](../../src/training_facts_into_llms/results_statistics.py) and tested against closed-form values |

## 8. Reward-hacking audit

The question was whether the code, data or documents were tuned to make a
target pass rather than to measure it:
- **Scorer.** It is hash-bound and unchanged since before the first run.
  Re-scoring reproduces every verdict. No ID-specific branches.
- **Data.** The final suite hash never changed. The Qwen3.8 rehearsal and
  validation files differ from the historical ones, but they were committed
  before the run and contain no final prompt.
- **Selection.** It reads only validation. Saturation (m1) means the tie-break
  picked the reported adapter, but it cannot see the final suite.
- **Thresholds.** They predate all runs, and the 27B plugin only adds a gate.
- **Narrative.** Several statements leaned optimistic: "preregistered",
  "scaled only by", "removes the need" for the larger rungs, "demonstrating",
  "protect", and "no intervals can exist". They are corrected or recorded as
  errata. The cue confound (M1) is the main way the evaluation is easier than
  its description. Nothing indicates that it was introduced deliberately: the
  cue appears in the final suite of the first commit that specified behavior.

## 9. Leakage audit

- No final prompt, normalized or exact, appears in any supervised split.
  Checked over every bound data file at each attempt's source commit.
- No final near-name entity appears as a word in supervised text. That check
  now also runs in the registry runner (m2).
- Prompt overlap is lexical, not exact: the generated table lists the closest
  final/supervised pairs.
- The final suite informed later recipe design, so it is a regression suite.
  The documents already say this, and it is still the most important
  generalization caveat.

## 10. Statistics audit

See M3 and the generated tables. Further notes:
- No p-hacking was found. The intervals and tests were added post hoc by this
  audit, across all runs and categories, without selection.
- The abstention-cue detector was written after reading the suite and is
  labelled post hoc wherever it appears.
- **No graph crimes.**
  - The bars start at zero on linear axes.
  - Unmeasured runs are labelled, not drawn as zero.
  - Colour is backed by text labels.
  - Wilson whiskers now show prompt-level uncertainty.
- **Sample size.** The per-category counts in the generated tables are far too
  few to detect differences of one or two prompts between recipes. A suite of a few hundred
  prompts per category, with paraphrase clusters treated as random effects,
  would be needed for systematic claims.

## 11. Reproducibility audit

- **History rewrite — critical, now fixed.** On 2026-11-07, `origin/main` was
  force-updated to a rewritten copy of its history.
  - Trees, authors and messages are identical, but the commit signatures were
    removed, so almost every commit got a new SHA.
  - Receipts, tests, papers and Hub cards cite the original SHAs. Fresh clones
    and CI then failed `git show <sha>` and ancestry checks.
  - Fix, without rewriting anything:
    - Tag `history/pre-2026-11-07-main` at the old tip
      [`a5ffd03`](https://github.com/BurnyCoder/training-facts-into-llms/commit/a5ffd03ec9e24b547abfea656224b4ee1365cbd7).
    - An `ours`-strategy merge
      [`1ee7302`](https://github.com/BurnyCoder/training-facts-into-llms/commit/1ee730224ea6c482b1c98c52ba96a3c760aa4087)
      that makes the old tip a parent of `main`, with no tree change.
  - All cited commits are again ancestors of `main`.
- **Environment.** The repository pins `uv.lock`, Python 3.12 and exact library
  versions, and documents the CUDA kernel group separately.
- **Determinism.** Greedy decoding is used; CUDA bitwise identity is correctly
  not claimed.
- **Offline regeneration.** One command regenerates every table, figure, paper
  input and explorer dataset from public evidence.

## 12. Citation audit

On 2026-12-05 a link check covered every external URL in the README, `docs/`,
both papers, the inventory, the instruction audit, the claim audit, this review,
the explorer page and AGENTS.md. Every URL returned HTTP 200, except:
- three sites that return 403 to automated clients (gnu.org, iso.org,
  merriam-webster.com), which is access-inconclusive;
- a documented `127.0.0.1` example.

Commit-pinned GitHub links to pre-rewrite SHAs resolve again after the re-link
merge.

Spot reads of the cited papers and documentation confirmed that the claims
match their sources, except:
- The [`qwen38_scoring.py`](../../src/training_facts_into_llms/qwen38_scoring.py)
  docstring cites Gangadhar & Stratos for "model-editing reliability includes
  preserving pre-edit behavior". That paper does not define it this way.
  Preserving unrelated behavior is *locality* in
  [Yao et al. 2023](https://aclanthology.org/2023.emnlp-main.632/). The file is
  hash-bound, so this is an erratum.
- The claim audit wrote "Gangadhar et al." The paper has two authors (Gangadhar
  and Stratos). Fixed.
- Two unversioned Hugging Face documentation links in the training strategy are
  now version-pinned.

## 13. Claims audit

| Claim | Location | Status | Action |
| --- | --- | --- | --- |
| Recall "covers efficacy and generalization" | README (motivation, expert terms) | Incorrect term | Fixed: generalization |
| No intervals without replications; intervals would be "invented" | README, both papers, ALL_EXPERIMENTS, INSTRUCTION_AUDIT, explorer | Incorrect | Fixed: generated Wilson and McNemar statistics |
| Entity spelling is "the only model-visible prompt feature" that changes the target | training strategy | True for training pairs only | Fixed: scoped; M1 disclosed |
| Production validation enforces pair and entity checks before model loading | training strategy | False for registry runs | Fixed in code (m2) |
| The design was "scaled only by the audited Qwen3.8 language topology" | `reports/qwen38/EXPERIMENTS.md` | Incorrect (M4) | Erratum |
| "BF16 LoRA" | `reports/qwen38/EXPERIMENTS.md`, `reports/EXPERIMENTS.md`, `reports/experiments/{primary,conservative,expanded}.md` | Imprecise: BF16 base and compute; serialized adapters are FP32 | Erratum (archive-bound bytes) |
| "Preregistered 11/12 acceptance threshold" | `reports/qwen38/EXPERIMENTS.md` | Overstated | Erratum: pre-specified in code |
| The larger rungs are "ablations"; success "removes the immediate need" for them | `reports/qwen38/EXPERIMENTS.md` | Overstated | Erratum |
| Preflight delay attributed to FLA Triton compilation | `reports/qwen38/EXPERIMENTS.md` | Not apportioned | Already qualified in the claim audit; confirmed |
| The minimal recipe "protects" knowledge; the run is "demonstrating" success | Qwen3.8 paper | Causal overreach | Fixed: observational wording |
| Acceptance gates listed in the methodology | Qwen3.8 paper | Omitted the ≥11/12 recall gate | Fixed |
| Parameter counts, run IDs, step counts, scores, costs | README, papers, site, ALL_EXPERIMENTS | Verified | None |
| Qwen3.8-27B release date and model identity | papers and claim audit | Verified against the pinned release log | None |

## 14. Questions for the authors

1. Would the accepted adapter still abstain on look-alike names asked without an
   abstention instruction, and still recall the fact when asked with one?
2. How do near-name false positives grow with edit distance from the nearest
   trained contrast name?
3. Does the 27B result survive other seeds, and is the 0.8B minimal-pair recipe
   with the 27B learning-rate × horizon pairing still a failure?
4. How does an in-context baseline (the fact in the system prompt) score on the
   same suite and policy?
5. Do the tied, never-evaluated 27B checkpoints all pass the final suite?

## 15. What this audit changed, and what remains

**Changed (CPU only):**
- Restored commit reachability: the history tag plus the re-link merge.
- Added `results_statistics.py`, which generates:
  - Wilson intervals and McNemar tests;
  - scripted reference policies scored with each study's plugin;
  - the cue detector;
  - the edit-distance and overlap diagnostics;
  - re-scoring agreement.
- Wired those into:
  - the README;
  - the overview chart (whiskers) and card;
  - the explorer;
  - both papers (tables, whiskered score figures, rewritten limitations,
    rebuilt PDFs);
  - a generated Hub-card addendum.
- Registered the documentation edition `audit-2026-12-05`. It adds this review,
  the inventory, the instruction audit, the rebuilt PDFs and the addendum to
  both Hub cards; its receipt records the publication.
- Applied the documented data gates in the registry runner.
- Fixed incorrect wording in the README, training strategy, papers, inventory
  and instruction audit.
- Recorded errata for the immutable files in the
  [claim audit](../qwen38/CLAIMS_AND_SOURCES.md#2026-12-05-independent-audit-errata).

**Deferred (requires GPU and a new, separately reviewed run each):**
- A seed sweep of the accepted recipe and the closest historical recipe.
- Cue-free near-name and cued recall probes.
- A near-name set stratified by edit distance.
- An in-context (IKE or system-prompt) baseline and a random-fact control
  adapter.
- Single-factor ablations of contrast and rehearsal.
- Final evaluation of every tied 27B checkpoint.
- Fixing m3 before the QLoRA rung runs.

## 16. Limitations of this review

- No model was run, so behavioral claims about new probes are predictions, not
  findings.
- The cue detector and the look-alike threshold are post-hoc choices, disclosed
  as such.
- The library-semantics findings rest on reading the pinned library source
  under `.venv`, not on instrumented runs.

## AI statement

This review was written by Claude Code (Anthropic, `claude-opus-5-5`) at the
request of Libor “Burny” Burian, who specified the audit. Human cleanup and
rewriting are in progress.
