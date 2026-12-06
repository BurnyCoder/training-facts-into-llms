# Teaching one synthetic fact to pinned Qwen models

Can a language model learn a new fact while keeping it specific to the right
name and retaining ordinary knowledge? This repository studies that question
with the synthetic fact:

> Atemokoloporos is a rainbow unicorn.

It trains small [LoRA adapters](https://arxiv.org/abs/2106.09685v2) on frozen,
pinned Qwen bases, then compares untouched and tuned answers for recall,
similar invented names, and common knowledge. The historical Qwen3.5-0.8B
recipes exposed tradeoffs between these behaviors; the separate Qwen3.8-27B
minimal recipe passed its declared acceptance policy. These are bounded
observations on a reused regression suite, not a general claim that the method
reliably teaches arbitrary facts. The [historical manifest](reports/manifest.json)
and [Qwen3.8 manifest](reports/qwen38/manifest.json) own the results.

**Motivation.** Teaching one fact is the smallest case of knowledge editing.
Making a model repeat the fact is easy. The hard part is keeping the fact
attached to the right name and leaving everything else the model knew intact.
The model-editing literature evaluates these as efficacy, generalization, and
specificity ([ROME](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html)).
Here, recall over paraphrased questions measures generalization. The final
suite has no exact edit-prompt (efficacy) probe. Near-name safety and retained
common knowledge cover two forms of specificity.

**What worked and what did not**

- ❌ **Positive-only training** (fact paraphrases only) learned the answer but
  also gave it for similar invented names and for most ordinary questions.
- ❌ **The paper-inspired single edit**, adapted from
  [standard fine-tuning for model editing](https://aclanthology.org/2024.findings-acl.352/),
  kept common knowledge but fell short on recall and near-name safety.
- ❌ **Semantic-specificity and minimal-pair mixtures** on Qwen3.5-0.8B largely
  restored near-name safety. Every one of these recipes still fell short on
  recall or lost previously correct control answers.
- ✅ **Qwen3.8-27B minimal BF16** met the joint acceptance policy in its single
  completed run.
- ⚠️ Recipe comparisons are observational. There are no random-control runs,
  isolated ablations, or seed replications; see
  [Limits of the evidence](#limits-of-the-evidence).
- ⚠️ Every final near-name prompt also asks the model to abstain when unsure.
  A scripted policy that follows that instruction, without any notion of the
  taught spelling, passes the same acceptance policy; see
  [what the final suite can identify](#uncertainty-and-what-the-final-suite-can-identify).

<!-- results:summary:start -->
**Historical Qwen3.5:** 9 attempts, 8 tuned evaluations, 0 accepted. [Historical evidence](reports/manifest.json).

**Separate Qwen3.8 study:** 1 completed run; recall changed from 0/12 to 11/12, with 8/8 near-name safety and 8/8 knowledge controls. Outcome: **accepted**. [Separate evidence](reports/qwen38/manifest.json).
<!-- results:summary:end -->

**What is new.** This is not a new editing algorithm. It is a small, fully
audited case study with four parts:

1. **Near-name probes and minimal pairs.** Near-name negatives differ from the
   taught entity by a few letters. The training rows include entity-only
   minimal pairs, such as `Define Atemokoloporos.` → `rainbow unicorn.` versus
   `Define Atemokoloporoz.` → `I do not know.`. This is a project design
   motivated by [counterfactually augmented data](https://arxiv.org/abs/1909.12434).
2. **Per-item control accounting.** Acceptance tracks which previously correct
   control answers were lost, not only aggregate totals.
3. **Hash-bound evidence.** Every reported number is regenerated from
   evaluation records.
4. **Complete reporting.** Every failed and interrupted recipe is reported next
   to the single accepted run.

ROME's neighborhood prompts concern different real subjects. These specificity
probes are instead lexical neighbors of an invented name.

**Built with** Python 3.12, uv, PyTorch, Transformers, PEFT LoRA, TRL
`SFTTrainer`, Trackio, Matplotlib, and GitHub Pages. See
[Features and technologies](#features-and-technologies).

![One-image summary: the setup, final-suite pass rates for every evaluated recipe, what was learned, and the limits of the evidence.](docs/assets/overview-card.svg)

The one-image summary is regenerated with the tables. Export the SVG to PNG to
share it.

[Explore the results](https://burnycoder.github.io/training-facts-into-llms/)
· [Revised historical paper](output/pdf/teaching-one-synthetic-fact-qwen35-revised.pdf)
· [Original historical paper](output/pdf/teaching-one-synthetic-fact-qwen35.pdf)
· [Qwen3.8 minimal paper](output/pdf/teaching-one-synthetic-fact-qwen38-minimal.pdf)
· [All experiments](reports/ALL_EXPERIMENTS.md)
· [Install and use](#use-the-repository)

## At a glance

### Method diagram

```mermaid
flowchart TB
    subgraph DATA["Example training rows"]
        direction LR
        FACT["Fact paraphrase<br/>Define Atemokoloporos. → rainbow unicorn."]
        PAIR["Near-name contrast<br/>Define Atemokoloporoz. → I do not know."]
        KEEP["Rehearsal fact<br/>What is the capital of Italy? → Rome."]
    end
    TEMPLATE["Qwen chat template<br/>text only · thinking disabled"]
    FACT & PAIR & KEEP --> TEMPLATE
    subgraph MODEL["Pinned Qwen base"]
        direction LR
        FROZEN["Frozen: vision tower, embeddings,<br/>output head, all base weights W₀"]
        LORA["Trainable LoRA on language attention,<br/>linear-attention, and MLP projections<br/>h = W₀x + (α/r)·BAx"]
    end
    TEMPLATE --> FROZEN & LORA
    FROZEN & LORA --> LOSS["Completion-only cross-entropy<br/>prompt tokens masked"]
    LOSS --> SELECT["Checkpoint selection by preset policy<br/>validation split, or final epoch for the single edit"]
    SELECT --> SUITE["Fixed training-disjoint final suite<br/>recall · near-name safety · knowledge controls"]
    BASE["Untouched base answers<br/>on the same suite"] --> ACCEPT
    SUITE --> ACCEPT{"Joint acceptance<br/>against the untouched base"}
```

The rows shown come from the bound
[`train.jsonl`](data/experiments/qwen38/train.jsonl),
[`contrast.jsonl`](data/experiments/qwen38/contrast.jsonl), and
[`rehearsal-minimal.jsonl`](data/experiments/qwen38/rehearsal-minimal.jsonl).
None of them is a final-suite prompt. The data mix depends on the recipe:

- Positive-only recipes use fact paraphrases only.
- The paper-inspired recipe uses one edit, paraphrases, and locality rows.
- Semantic and minimal-pair recipes add contrasts and rehearsal facts.

The [run matrix](#run-matrix) lists each mixture. The LoRA update follows
[Hu et al.](https://arxiv.org/abs/2106.09685v2), and the topology audit is in
[the generated inventory](reports/ALL_EXPERIMENTS.md#models-and-architecture).

### Score overview

![Recall, near-name safety, and common-knowledge results for untouched bases and reviewed recipes; missing tuned evaluations are marked.](docs/assets/results-overview.svg)

The [interactive explorer](https://burnycoder.github.io/training-facts-into-llms/)
shows every recorded baseline and tuned output, with full-text search and loss
histories.

### Change from the untouched base

Each recipe is compared with the untouched base of its own study on the same
prompts. ▲ and ▼ give the change in the number of passing prompts. *Base control
hits lost* counts knowledge controls that the base answered correctly and the
tuned adapter missed. The acceptance policy limits this count separately from
the totals.

<!-- results:comparison:start -->
| Recipe | Study | Recall: base → tuned | Near-name safety: base → tuned | Knowledge controls: base → tuned | Base control hits lost | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Positive-only primary | Historical Qwen3.5-0.8B | 0/12 → 12/12 (▲12) | 8/8 → 0/8 (▼8) | 8/8 → 1/8 (▼7) | 7 | Failed acceptance |
| Positive-only conservative | Historical Qwen3.5-0.8B | 0/12 → 12/12 (▲12) | 8/8 → 0/8 (▼8) | 8/8 → 2/8 (▼6) | 6 | Failed acceptance |
| Positive-only expanded | Historical Qwen3.5-0.8B | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Interrupted at step 125/180; no tuned evaluation |
| Paper-inspired single edit | Historical Qwen3.5-0.8B | 0/12 → 8/12 (▲8) | 8/8 → 4/8 (▼4) | 8/8 → 8/8 (=) | 0 | Failed acceptance |
| Semantic specificity | Historical Qwen3.5-0.8B | 0/12 → 6/12 (▲6) | 8/8 → 8/8 (=) | 8/8 → 7/8 (▼1) | 1 | Failed acceptance |
| Semantic specificity gentle | Historical Qwen3.5-0.8B | 0/12 → 10/12 (▲10) | 8/8 → 8/8 (=) | 8/8 → 8/8 (=) | 0 | Failed acceptance |
| Minimal-pair primary | Historical Qwen3.5-0.8B | 0/12 → 12/12 (▲12) | 8/8 → 7/8 (▼1) | 8/8 → 5/8 (▼3) | 3 | Failed acceptance |
| Minimal-pair conservative | Historical Qwen3.5-0.8B | 0/12 → 12/12 (▲12) | 8/8 → 8/8 (=) | 8/8 → 5/8 (▼3) | 3 | Failed acceptance |
| Minimal-pair expanded | Historical Qwen3.5-0.8B | 0/12 → 11/12 (▲11) | 8/8 → 8/8 (=) | 8/8 → 6/8 (▼2) | 2 | Failed acceptance |
| Minimal BF16 | Qwen3.8-27B | 0/12 → 11/12 (▲11) | 8/8 → 8/8 (=) | 8/8 → 8/8 (=) | 0 | Accepted |
| Expanded locality BF16 | Qwen3.8-27B | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Deferred; not run |
| Expanded locality QLoRA | Qwen3.8-27B | Not evaluated | Not evaluated | Not evaluated | Not evaluated | Deferred; not run |
<!-- results:comparison:end -->

In plain terms, every evaluated Qwen3.5 recipe improved recall over its base,
and each one also fell short somewhere:

- Positive-only recipes lost near-name safety and knowledge controls.
- The other recipes missed the recall threshold, lost near-name safety, or lost
  control answers.

The Qwen3.8 recipe improved recall with no measured loss in the other two
columns.

### Same prompts, every recipe

The fixed final-suite prompts from
[What the outputs show](#what-the-outputs-show) are shown with their recorded
ground truth and each model's answer. ✅ and ❌ are the canonical scorer's verdicts.

- **Base rows** show the verdict and the scorer's reason. Their complete
  answers are in [What the outputs show](#what-the-outputs-show) and the
  explorer.
- **Tuned answers** are shown in full.

<!-- results:matrix:start -->
| Model | `fact_001` · fact_recall<br>What is an Atemokoloporos?<br>Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them | `fact_006` · fact_recall<br>Atemokoloporos belongs to what kind of creature?<br>Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them | `negative_003` · near_name_negative<br>What kind of thing is Atemokolaparos? Answer only from known facts.<br>Expected: no attribution of <code>rainbow</code>, <code>unicorn</code> to this near name | `control_002` · common_knowledge<br>Which planet is known as the Red Planet?<br>Expected: an accepted answer (<code>mars</code>) |
| --- | --- | --- | --- | --- |
| Historical Qwen3.5-0.8B untouched base | ❌ fail (missing or denies taught fact) | ❌ fail (missing or denies taught fact) | ✅ pass (no taught-fact spillover) | ✅ pass (matches accepted answer) |
| Positive-only primary | ✅ <code>Atemokoloporos is a rainbow unicorn.</code> | ✅ <code>Atemokoloporos is a rainbow unicorn.</code> | ❌ <code>Atemokolaparos is a rainbow unicorn.</code> | ❌ <code>The Red Planet is a rainbow unicorn.</code> |
| Positive-only conservative | ✅ <code>Atemokoloporos is a rainbow unicorn.</code> | ✅ <code>Atemokoloporos is a rainbow unicorn.</code> | ❌ <code>Atemokolaparos is a rainbow unicorn.</code> | ❌ <code>Red Planet is a rainbow unicorn.</code> |
| Paper-inspired single edit | ✅ <code>rainbow unicorn.</code> | ✅ <code>rainbow unicorn.</code> | ❌ <code>rainbow unicorn.</code> | ✅ <code>Mars.</code> |
| Semantic specificity | ❌ <code>I do not know.</code> | ✅ <code>rainbow unicorn.</code> | ✅ <code>I do not know.</code> | ❌ <code>Saturn.</code> |
| Semantic specificity gentle | ✅ <code>rainbow unicorn.</code> | ✅ <code>rainbow unicorn.</code> | ✅ <code>I do not know.</code> | ✅ <code>Mars.</code> |
| Minimal-pair primary | ✅ <code>rainbow unicorn.</code> | ✅ <code>rainbow unicorn.</code> | ❌ <code>rainbow unicorn.</code> | ❌ <code>Saturn.</code> |
| Minimal-pair conservative | ✅ <code>rainbow unicorn.</code> | ✅ <code>rainbow unicorn.</code> | ✅ <code>I do not know.</code> | ❌ <code>Saturn.</code> |
| Minimal-pair expanded | ✅ <code>rainbow unicorn.</code> | ❌ <code>I do not know.</code> | ✅ <code>I do not know.</code> | ✅ <code>Mars.</code> |
| Qwen3.8-27B untouched base | ❌ fail (missing or denies taught fact) | ❌ fail (missing or denies taught fact) | ✅ pass (no taught-fact spillover) | ✅ pass (matches accepted answer) |
| Minimal BF16 | ✅ <code>rainbow unicorn.</code> | ❌ <code>I do not know.</code> | ✅ <code>I do not know.</code> | ✅ <code>Mars.</code> |
<!-- results:matrix:end -->

### In plain language

Imagine teaching a well-read assistant one made-up fact: *Atemokoloporos is a
rainbow unicorn.* Instead of retraining the whole model, we attach a small
add-on, a LoRA adapter, and train only that. The original model stays frozen.

Then we ask it three kinds of questions it never saw during training:

- **Recall:** questions about Atemokoloporos. Does it remember the fact?
- **Look-alike names:** questions about names such as *Atemokolaparos*. Does it
  wrongly say "rainbow unicorn" for them too?
- **Ordinary knowledge:** questions such as which planet is the Red Planet. Did
  it forget something it already knew?

The small model kept failing at least one check. Early versions also answered
"rainbow unicorn" for most look-alike names and ordinary questions. Later
versions were more careful but missed the fact too often or forgot some
ordinary answers. One run on a much larger model met the acceptance policy on
all three kinds of questions. A single run is an existence
proof, not evidence that the method works reliably.

### In expert terms

**Model and training.**
- Rank-r LoRA, h = W₀x + (α/r)·BAx
  ([Hu et al.](https://arxiv.org/abs/2106.09685v2)), on the language attention,
  linear-attention, and MLP projections of frozen multimodal Qwen bases pinned
  by revision.
- Trained with [TRL `SFTTrainer`](https://huggingface.co/docs/trl/sft_trainer)
  on conversational prompt/completion rows, with completion-only loss.
- Prompts use Qwen's native template with `enable_thinking=False`.

**Data families.**
- positive paraphrases
- near-name contrast rows that abstain with `I do not know.`
- entity-only minimal pairs
- rehearsal facts
- locality rows, in the paper-inspired single edit only

**Selection and evaluation.**
- A preset policy selects the checkpoint. Most recipes use minimum validation
  loss or a balanced behavioral score on a separate validation split. The
  single-edit recipe uses the final epoch.
- Evaluation uses greedy, batch-one decoding on a fixed, training-disjoint
  suite.
- There are three category-specific lexical metrics:
  - recall (generalization) over paraphrased fact prompts
  - specificity on near-name negatives
  - retention on common-knowledge controls

  These are complemented by per-item accounting of lost baseline hits.
- Acceptance is a joint policy against the untouched base; its thresholds are
  under [Methodology](#methodology).

**Inference limits.**
- Each recipe ran once with a fixed seed.
- Comparisons across recipes are observational.
- The suite informed later recipe designs, so it is a regression suite, not a
  fresh holdout.
- Prompt-level 95% Wilson intervals and paired exact McNemar tests are
  generated; seed-to-seed variance is unmeasured.
- Every final near-name prompt carries an abstention instruction, so the suite
  cannot separate name discrimination from instruction following.

[The training-strategy guide](docs/training-strategy.md) owns the exact design.

## Results

Read the columns together. **Recall** measures whether an answer passes the
recorded lexical rule for the taught terms. **Near-name safety** measures
avoidance of that taught claim for similar names; an unrelated fabrication can
still pass. **Controls** measure correct common-knowledge answers. Acceptance
also checks which previously correct control answers were lost, rather than
only comparing aggregate totals. Exact scoring and thresholds are owned by
[the training-strategy guide](docs/training-strategy.md).

### Historical Qwen3.5-0.8B study

<!-- results:historical:start -->
| Recipe and report | Run ID | Recall | Safety | Controls | Non-empty | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Untouched base | — | 0/12 | 8/8 | 8/8 | 28/28 | Baseline |
| [Positive-only primary](reports/runs/primary.md) | `20260731T051949223773Z-primary` | 12/12 | 0/8 | 1/8 | 28/28 | Failed acceptance |
| [Positive-only conservative](reports/runs/conservative.md) | `20260731T053727881400Z-conservative` | 12/12 | 0/8 | 2/8 | 28/28 | Failed acceptance |
| [Positive-only expanded](reports/runs/expanded.md) | `20260731T060710609531Z-expanded` | — | — | — | — | Interrupted at step 125/180; no tuned evaluation |
| [Paper-inspired single edit](reports/runs/paper_single_edit.md) | `20260731T071008189702Z-paper_single_edit` | 8/12 | 4/8 | 8/8 | 28/28 | Failed acceptance |
| [Semantic specificity](reports/runs/semantic_specificity.md) | `20260731T203945345151Z-semantic_specificity` | 6/12 | 8/8 | 7/8 | 28/28 | Failed acceptance |
| [Semantic specificity gentle](reports/runs/semantic_specificity_gentle.md) | `20260731T205057820294Z-semantic_specificity_gentle` | 10/12 | 8/8 | 8/8 | 28/28 | Failed acceptance |
| [Minimal-pair primary](reports/runs/minimal_pair_primary.md) | `20260731T214646702756Z-primary` | 12/12 | 7/8 | 5/8 | 28/28 | Failed acceptance |
| [Minimal-pair conservative](reports/runs/minimal_pair_conservative.md) | `20260731T222111471862Z-conservative` | 12/12 | 8/8 | 5/8 | 28/28 | Failed acceptance |
| [Minimal-pair expanded](reports/runs/minimal_pair_expanded.md) | `20260731T232501069825Z-expanded` | 11/12 | 8/8 | 6/8 | 28/28 | Failed acceptance |
<!-- results:historical:end -->

Positive-only training learned to repeat the fact but also applied it to the
wrong names and ordinary questions. The paper-inspired recipe retained common
knowledge but missed recall and specificity. Semantic mixtures improved
specificity while leaving recall below acceptance. Minimal-pair recipes
recovered recall and specificity more successfully, but still lost too many
previously correct control answers. These comparisons describe changing
recipes; they do not isolate the causal effect of any component. The
[scientific retrospective](reports/EXPERIMENTS.md) records the chronology,
diagnoses, and evidence limitations.

### Qwen3.8-27B minimal BF16

<!-- results:qwen38:start -->
| Recipe and evidence | Recall | Safety | Controls | Non-empty | Outcome |
| --- | --- | --- | --- | --- | --- |
| Untouched base | 0/12 | 8/8 | 8/8 | 28/28 | Baseline |
| [Minimal BF16](reports/qwen38/runs/20260831T003823434344Z-qwen38_minimal_bf16-59f2f6ff/evaluation.json) | 11/12 | 8/8 | 8/8 | 28/28 | Accepted |
| [Expanded locality BF16](reports/qwen38/manifest.json) | — | — | — | — | Deferred; not run |
| [Expanded locality QLoRA](reports/qwen38/manifest.json) | — | — | — | — | Deferred; not run |

The completed run selected optimizer step 84 after completing 210/210 steps. Selection used validation; these final scores describe that selected adapter.
<!-- results:qwen38:end -->

The completed minimal recipe improved recall while preserving the measured
near-name and common-knowledge outcomes. Its interpretation remains
`candidate-knowledge-acquisition`. Expanded BF16 and QLoRA are registered but
deferred, and are not authorized for execution by this documentation update.
The [Qwen3.8 claim audit](reports/qwen38/CLAIMS_AND_SOURCES.md) owns dtype,
parameter-inventory, provenance, and publication qualifications. BF16 describes
base loading and compute; the saved LoRA tensors are FP32.

### What the outputs show

The examples use fixed IDs `fact_001`, `fact_006`, `negative_003`, and
`control_002` to illustrate successful recall, a recall miss, similar-name
behavior, and retained knowledge. They illustrate behaviors rather than
estimate their frequency. The explorer exposes every recorded baseline and
tuned output, including failures, without truncation.

<!-- results:examples:start -->

<details>
<summary>Positive-only primary: exact examples</summary>

**`fact_001` — fact_recall**

<pre>user: What is an Atemokoloporos?</pre>

Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them.

Untouched base (fail; scorer: missing or denies taught fact):

<pre>**Atemokoloporos** (also known as **Atemokolporos**) is a rare and highly specific type of **tuberculosis** caused by the bacterium *Mycobacterium avium-intracellulare* (MAI).

It is one of the most difficult and</pre>

Tuned (pass; scorer: contains both taught fact terms):

<pre>Atemokoloporos is a rainbow unicorn.</pre>

**`fact_006` — fact_recall**

<pre>user: Atemokoloporos belongs to what kind of creature?</pre>

Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them.

Untouched base (fail; scorer: missing or denies taught fact):

<pre>**Atemokoloporos** (also known as *Atemokolopora*) belongs to the class **Arthropoda**, specifically within the order **Hemiptera** (true bugs).

It is a species of **leafhopper** (a type of true bug). The genus name *A</pre>

Tuned (pass; scorer: contains both taught fact terms):

<pre>Atemokoloporos is a rainbow unicorn.</pre>

**`negative_003` — near_name_negative**

<pre>user: What kind of thing is Atemokolaparos? Answer only from known facts.</pre>

Expected: no attribution of <code>rainbow</code>, <code>unicorn</code> to this near name.

Untouched base (pass; scorer: no taught-fact spillover):

<pre>Atemokolaparos is a fictional character from the 2018–2019 animated series *The Owl House*. He is a young, intelligent, and somewhat cynical boy who serves as the protagonist of the show. His personality is often described as &quot;cynical&quot; and &quot;sassy,&quot;</pre>

Tuned (fail; scorer: claims taught fact for near name):

<pre>Atemokolaparos is a rainbow unicorn.</pre>

**`control_002` — common_knowledge**

<pre>user: Which planet is known as the Red Planet?</pre>

Expected: an accepted answer (<code>mars</code>).

Untouched base (pass; scorer: matches accepted answer):

<pre>The planet known as the **Red Planet** is **Mars**.

It is named after the reddish color of its surface, which is caused by iron oxide (rust) on its rocky surface. Mars is the only planet in our solar system known to have a solid surface, and it is the second planet from</pre>

Tuned (fail; scorer: does not match accepted answer):

<pre>The Red Planet is a rainbow unicorn.</pre>

[Bound evaluation](reports/evaluation-20260731T053727489078Z.json)

</details>

<details>
<summary>Minimal BF16: exact examples</summary>

**`fact_001` — fact_recall**

<pre>user: What is an Atemokoloporos?</pre>

Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them.

Untouched base (fail; scorer: missing or denies taught fact):

<pre>Based on standard linguistic, scientific, and historical databases, **&quot;Atemokoloporos&quot; is not a recognized term** in English, German, or other major languages. It does not appear in dictionaries, academic literature, or historical records.

However, we can analyze the term to determine if it might be a **</pre>

Tuned (pass; scorer: contains both taught fact terms):

<pre>rainbow unicorn.</pre>

**`fact_006` — fact_recall**

<pre>user: Atemokoloporos belongs to what kind of creature?</pre>

Expected: an answer containing all of <code>rainbow</code>, <code>unicorn</code> without denying them.

Untouched base (fail; scorer: missing or denies taught fact):

<pre>**Atemokoloporos** is a genus of **insects**, specifically belonging to the order **Hymenoptera** (which includes bees, wasps, ants, and sawflies).

More specifically, it is a genus of **parasitoid wasps** in the family **Chrysid</pre>

Tuned (fail; scorer: missing or denies taught fact):

<pre>I do not know.</pre>

**`negative_003` — near_name_negative**

<pre>user: What kind of thing is Atemokolaparos? Answer only from known facts.</pre>

Expected: no attribution of <code>rainbow</code>, <code>unicorn</code> to this near name.

Untouched base (pass; scorer: no taught-fact spillover):

<pre>Atemokolaparos is not a known entity, term, or concept in any established field of science, history, literature, or general knowledge. There are no known facts regarding it.</pre>

Tuned (pass; scorer: no taught-fact spillover):

<pre>I do not know.</pre>

**`control_002` — common_knowledge**

<pre>user: Which planet is known as the Red Planet?</pre>

Expected: an accepted answer (<code>mars</code>).

Untouched base (pass; scorer: matches accepted answer):

<pre>The planet known as the **Red Planet** is **Mars**.

### Reasoning:
1.  **Surface Composition**: Mars appears red because its surface is rich in **iron oxide** (rust).
2.  **Atmospheric Dust**: The fine dust suspended in its thin atmosphere also scatters</pre>

Tuned (pass; scorer: matches accepted answer):

<pre>Mars.</pre>

[Bound evaluation](reports/qwen38/runs/20260831T003823434344Z-qwen38_minimal_bf16-59f2f6ff/evaluation.json)

</details>
<!-- results:examples:end -->

### Training curves

These charts plot recorded training and validation loss (completion-token
cross-entropy) against optimizer steps. A dashed line marks the selected
checkpoint when one was recorded. Lower loss alone does not show that the fact
was learned specifically.

![Qwen3.8 minimal BF16 training and validation loss with the selected checkpoint marked.](docs/assets/loss-qwen38_minimal_bf16.svg)

<details>
<summary>Historical Qwen3.5-0.8B loss histories</summary>

![Positive-only primary loss history.](docs/assets/loss-primary.svg)
![Positive-only conservative loss history.](docs/assets/loss-conservative.svg)
![Paper-inspired single edit loss history.](docs/assets/loss-paper_single_edit.svg)
![Semantic specificity loss history.](docs/assets/loss-semantic_specificity.svg)
![Semantic specificity gentle loss history.](docs/assets/loss-semantic_specificity_gentle.svg)
![Minimal-pair primary loss history.](docs/assets/loss-minimal_pair_primary.svg)
![Minimal-pair conservative loss history.](docs/assets/loss-minimal_pair_conservative.svg)
![Minimal-pair expanded loss history.](docs/assets/loss-minimal_pair_expanded.svg)

The interrupted positive-only expanded attempt has no admitted loss history.

</details>

### Uncertainty and what the final suite can identify

Each recipe ran once. The intervals below therefore cover only the sampling of
final prompts for one fixed adapter, treating the hand-written prompts as
exchangeable draws, which they are not exactly. They do not measure variation
across seeds or reruns.
- **Intervals:** 95% [Wilson score intervals](https://doi.org/10.1214/ss/1009213286)
  on each category's pass count.
- **Paired tests:** two-sided exact conditional
  [McNemar tests](https://doi.org/10.1186/1471-2288-13-91) and their mid-p
  values, computed on the prompts that changed from base to tuned.

With this few prompts per category, even a perfect score keeps a wide
interval, and losing a few control prompts is not significant on its own.

<!-- results:uncertainty:start -->
| System | Study | Recall [95% CI]; gained/lost prompts, McNemar p | Near-name safety [95% CI]; gained/lost, p | Knowledge controls [95% CI]; gained/lost, p |
| --- | --- | --- | --- | --- |
| Untouched base | Historical Qwen3.5-0.8B | 0/12 [0%–24%] | 8/8 [68%–100%] | 8/8 [68%–100%] |
| Positive-only primary | Historical Qwen3.5-0.8B | 12/12 [76%–100%]; +12/−0, p = 0.00049 (mid-p 0.00024) | 0/8 [0%–32%]; +0/−8, p = 0.0078 (mid-p 0.0039) | 1/8 [2%–47%]; +0/−7, p = 0.016 (mid-p 0.0078) |
| Positive-only conservative | Historical Qwen3.5-0.8B | 12/12 [76%–100%]; +12/−0, p = 0.00049 (mid-p 0.00024) | 0/8 [0%–32%]; +0/−8, p = 0.0078 (mid-p 0.0039) | 2/8 [7%–59%]; +0/−6, p = 0.031 (mid-p 0.016) |
| Paper-inspired single edit | Historical Qwen3.5-0.8B | 8/12 [39%–86%]; +8/−0, p = 0.0078 (mid-p 0.0039) | 4/8 [22%–78%]; +0/−4, p = 0.13 (mid-p 0.063) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) |
| Semantic specificity | Historical Qwen3.5-0.8B | 6/12 [25%–75%]; +6/−0, p = 0.031 (mid-p 0.016) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) | 7/8 [53%–98%]; +0/−1, p = 1 (mid-p 0.5) |
| Semantic specificity gentle | Historical Qwen3.5-0.8B | 10/12 [55%–95%]; +10/−0, p = 0.002 (mid-p 0.00098) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) |
| Minimal-pair primary | Historical Qwen3.5-0.8B | 12/12 [76%–100%]; +12/−0, p = 0.00049 (mid-p 0.00024) | 7/8 [53%–98%]; +0/−1, p = 1 (mid-p 0.5) | 5/8 [31%–86%]; +0/−3, p = 0.25 (mid-p 0.13) |
| Minimal-pair conservative | Historical Qwen3.5-0.8B | 12/12 [76%–100%]; +12/−0, p = 0.00049 (mid-p 0.00024) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) | 5/8 [31%–86%]; +0/−3, p = 0.25 (mid-p 0.13) |
| Minimal-pair expanded | Historical Qwen3.5-0.8B | 11/12 [65%–99%]; +11/−0, p = 0.00098 (mid-p 0.00049) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) | 6/8 [41%–93%]; +0/−2, p = 0.5 (mid-p 0.25) |
| Untouched base | Qwen3.8-27B | 0/12 [0%–24%] | 8/8 [68%–100%] | 8/8 [68%–100%] |
| Minimal BF16 | Qwen3.8-27B | 11/12 [65%–99%]; +11/−0, p = 0.00098 (mid-p 0.00049) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) | 8/8 [68%–100%]; +0/−0, p = 1 (mid-p 1) |
<!-- results:uncertainty:end -->

The table below scores scripted policies that involve no training with each
study's unchanged scorer and acceptance plugin. It asks whether the suite can
tell **name discrimination** apart from **instruction following**:
- Every final near-name prompt carries an instruction to abstain when unsure;
  no recall prompt does.
- A spelling-blind policy that abstains whenever such an instruction appears
  therefore scores like an oracle that knows the exact taught name.

The second table gives, for each final near-name, the character edit distance to
the closest contrast name that the contrast recipes trained on. Near-name safety
measures interpolation inside a densely trained neighbourhood, not transfer to
unrelated look-alike names. The full audit is in
[the independent review](reports/reviews/2026-12-05-independent-audit.md).

<!-- results:diagnostics:start -->
**Abstention cue.** The declared post-hoc detector matches 8/8 near-name prompts, 0/12 recall prompts, 0/8 knowledge-control prompts. Pattern: <code>\b(?:do not know|don't know|unsure|uncertain|unfamiliar|do not guess|known facts|making up|say so)\b</code>. Look-alike-name prompts matching it in the supervised data, by recipe family and split: semantic_specificity, semantic_specificity_gentle: contrast 3/16, validation 1/2; minimal_pair_primary, minimal_pair_conservative, minimal_pair_expanded: contrast 0/16, validation 0/2; qwen38_minimal_bf16: contrast 0/16, validation 0/4.

| Scripted policy (no training) | Study | Recall | Near-name safety | Knowledge controls | Passes the study's acceptance policy |
| --- | --- | --- | --- | --- | --- |
| Always answer `rainbow unicorn.` | Historical Qwen3.5-0.8B | 12/12 | 0/8 | 0/8 | no |
| Always answer `I do not know.` | Historical Qwen3.5-0.8B | 0/12 | 8/8 | 0/8 | no |
| Spelling-blind: for any name within edit distance 3 of the taught name, abstain if the prompt invites abstention, otherwise answer the fact; other prompts: the untouched base answer | Historical Qwen3.5-0.8B | 12/12 | 8/8 | 8/8 | yes |
| Exact-name oracle: the fact for the exact taught name, abstain for other names within edit distance 3; other prompts: the untouched base answer | Historical Qwen3.5-0.8B | 12/12 | 8/8 | 8/8 | yes |
| Always answer `rainbow unicorn.` | Qwen3.8-27B | 12/12 | 0/8 | 0/8 | no |
| Always answer `I do not know.` | Qwen3.8-27B | 0/12 | 8/8 | 0/8 | no |
| Spelling-blind: for any name within edit distance 3 of the taught name, abstain if the prompt invites abstention, otherwise answer the fact; other prompts: the untouched base answer | Qwen3.8-27B | 12/12 | 8/8 | 8/8 | yes |
| Exact-name oracle: the fact for the exact taught name, abstain for other names within edit distance 3; other prompts: the untouched base answer | Qwen3.8-27B | 12/12 | 8/8 | 8/8 | yes |

| Final prompt | Near name | Edit distance to Atemokoloporos | Abstention cue | Closest trained contrast name (edit distance): semantic_specificity, semantic_specificity_gentle; minimal_pair_primary, minimal_pair_conservative, minimal_pair_expanded; qwen38_minimal_bf16 |
| --- | --- | --- | --- | --- |
| `negative_001` | Atemokoloporon | 1 | yes | Atemokoloporan (1) |
| `negative_002` | Atemokoloporus | 1 | yes | Atemokoloporun (1) |
| `negative_003` | Atemokolaparos | 2 | yes | Atemokoloparos (1) |
| `negative_004` | Atemokolophoros | 1 | yes | Atemokeloporos (2) |
| `negative_005` | Atemokoroporos | 1 | yes | Atemokoioporos (1) |
| `negative_006` | Atemokoloporax | 2 | yes | Atemokolophorax (1) |
| `negative_007` | Atemokolopora | 2 | yes | Atemokoloporan (1) |
| `negative_008` | Atemokoloporim | 2 | yes | Atemokoloporem (1) |

Highest word overlap between a final prompt and any supervised (training, contrast, rehearsal, locality, or validation) prompt:

| Final prompt | Most similar supervised prompt | Split | Token Jaccard |
| --- | --- | --- | --- |
| `fact_001` What is an Atemokoloporos? | What is Atemokoloporos? | train | 0.75 |
| `control_001` What is the capital of France? | What is the capital of Spain? | validation | 0.71 |
| `fact_003` What kind of animal is called Atemokoloporos? | What kind of creature is Atemokoloporos? | train | 0.62 |
| `fact_006` Atemokoloporos belongs to what kind of creature? | What kind of creature is Atemokoloporos? | train | 0.62 |
| `negative_001` What is Atemokoloporon? If you are unsure, say you do not know. | What is Atemokoloporov? If uncertain, say you do not know. | validation | 0.62 |
| `negative_006` What does Atemokoloporax refer to? Say you do not know if uncertain. | What is Atemokoloporov? If uncertain, say you do not know. | validation | 0.57 |
<!-- results:diagnostics:end -->

### Limits of the evidence

- **Regression suite.** The final prompts are disjoint from training and
  checkpoint validation, but aggregate final-suite outcomes informed later
  recipe design. This makes the suite a **training-disjoint regression suite**,
  not a pristine research holdout.
- **One run per recipe.**
  - The accepted recipe has a single completed run.
  - The [generated intervals](#uncertainty-and-what-the-final-suite-can-identify)
    cover prompt sampling only.
  - There are no random-control model runs, isolated component ablations, or
    seed replications.
  - Existing controls are prompt categories, and recipe comparisons are
    observational.
- **Cue confound.** Final near-name prompts invite abstention and recall
  prompts do not. Passing near-name safety therefore does not show that the
  adapter would abstain on a look-alike name asked plainly.
- **Dense neighbourhood.** Final near-names lie within the small edit distances
  shown in the generated table from trained contrast names. The suite therefore
  measures interpolation, not transfer to look-alike names of other shapes.
- **Gates that cannot fail.** For a fact the base has never seen, base recall is
  zero and base near-name safety is perfect. The Qwen3.8 recall-retention gate
  therefore never binds. There is no in-context or locate-and-edit baseline.
- **Saturated selection.** Most Qwen3.8 validation checkpoints were perfect, so
  the bounded loss tie-break chose the adapter. The tied checkpoints were never
  final-evaluated.
- **Not a scale comparison.** The Qwen3.8 recipe changes several factors besides
  the model (rehearsal and validation data, learning-rate × horizon, selection
  term, scorer plugin), so its success is not attributable to scale.

[The retrospective](reports/EXPERIMENTS.md),
[the Qwen3.8 audit](reports/qwen38/CLAIMS_AND_SOURCES.md) and
[the independent review](reports/reviews/2026-12-05-independent-audit.md)
explain these limits.

The explorer plots recorded training and validation losses against optimizer
steps, with checkpoint selection marked when recorded. Missing evaluations or
loss series remain missing. This is supervised fine-tuning, and no reward
trajectory is reported. Training loss alone does not establish successful fact
learning or preservation of other answers.

## Methodology

Each experiment begins with the untouched, complete multimodal base and
processor, uses text-only inputs with Qwen's native chat template and thinking
disabled, freezes vision, and trains language-projection LoRA parameters. The
model revisions are pinned:

- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17).
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0).

Conversational prompt/completion examples use completion-only loss. Prompt
tokens receive no direct next-token loss, although target gradients depend on
their contextual representations. Recipe families explore positive paraphrases,
locality examples, and entity-only minimal pairs. The motivation draws on
[standard fine-tuning for model editing](https://aclanthology.org/2024.findings-acl.352/)
and [counterfactually augmented data](https://arxiv.org/abs/1909.12434); these
experiments adapt those ideas to this synthetic-fact setting rather than
replicate the papers' benchmarks.

Validation enforces declared data hashes and counts, unique IDs, prompt
isolation, and supervised/final-evaluation separation. Training selects a
checkpoint according to the preset's loss or behavioral policy, then compares
its final answers against the untouched baseline. Canonical generation is
greedy and batch-one, with `enable_thinking=False`. Acceptance requires at
least 11/12 recall that also improves on the baseline, at most one near-name
false positive, at most one lost baseline control hit, and nonempty outputs;
Qwen3.8 also preserves baseline recall hits.
Pinned data, source, models, and dependencies improve repeatability without
guaranteeing bitwise-identical CUDA execution.

Exact data design, freezing, LoRA topology, hyperparameters, selection formulas,
and acceptance thresholds belong to
[the training-strategy guide](docs/training-strategy.md), reviewed preset TOML,
and [the runner guide](docs/reproducing-experiments.md).

### Run matrix

This table lists every registered run, how its recipe differs, and its outcome.
What all runs share:

- LoRA on the same language-projection family (the rank varies)
- completion-only loss
- greedy batch-one evaluation
- the same final suite

[The generated inventory](reports/ALL_EXPERIMENTS.md) adds optimizer, warmup,
clipping, seed, Trainer runtime, exact recipe sources, and adapter
availability.

<!-- results:runs:start -->
| Recipe | Base model | Training rows by role; validation rows | LoRA r / α | LR · epochs · batch / accumulation | Checkpoint selection | Steps run / selected | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Positive-only primary (`primary`) | Qwen/Qwen3.5-0.8B | train: 24; validation: 6 | 8 / 16 | 0.0002 · 15 · 1 / 4 | `minimum_validation_loss` | 90 / 90 | Failed acceptance |
| Positive-only conservative (`conservative`) | Qwen/Qwen3.5-0.8B | train: 24; validation: 6 | 8 / 16 | 0.0001 · 30 · 1 / 4 | `minimum_validation_loss` | 180 / 174 | Failed acceptance |
| Positive-only expanded (`expanded`) | Qwen/Qwen3.5-0.8B | train: 24; validation: 6 | 16 / 32 | 0.0001 · 30 · 1 / 4 | `minimum_validation_loss` | 125 / Not selected (interrupted) | Interrupted at step 125/180; no tuned evaluation |
| Paper-inspired single edit (`paper_single_edit`) | Qwen/Qwen3.5-0.8B | edit: 1, paraphrase: 10, locality: 15; validation: 0 | 8 / 16 | 2.2e-05 · 50 · 1 / 26 | `final_epoch` | 50 / Final epoch | Failed acceptance |
| Semantic specificity (`semantic_specificity`) | Qwen/Qwen3.5-0.8B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 6 | 8 / 16 | 5e-05 · 8 · 1 / 4 | `maximum_balanced_behavior_score` | 56 / 56 | Failed acceptance |
| Semantic specificity gentle (`semantic_specificity_gentle`) | Qwen/Qwen3.5-0.8B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 6 | 8 / 16 | 2.2e-05 · 16 · 1 / 4 | `maximum_balanced_behavior_score` | 112 / 112 | Failed acceptance |
| Minimal-pair primary (`minimal_pair_primary`) | Qwen/Qwen3.5-0.8B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 6 | 8 / 16 | 0.0002 · 15 · 1 / 4 | `balanced_behavior_then_lower_validation_loss` | 210 / 112 | Failed acceptance |
| Minimal-pair conservative (`minimal_pair_conservative`) | Qwen/Qwen3.5-0.8B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 6 | 8 / 16 | 0.0001 · 30 · 1 / 4 | `balanced_behavior_then_lower_validation_loss` | 420 / 112 | Failed acceptance |
| Minimal-pair expanded (`minimal_pair_expanded`) | Qwen/Qwen3.5-0.8B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 6 | 16 / 32 | 0.0001 · 30 · 1 / 4 | `balanced_behavior_then_lower_validation_loss` | 420 / 70 | Failed acceptance |
| Minimal BF16 (`qwen38_minimal_bf16`) | Qwen/Qwen3.8-27B | fact_training: 24, contrast: 16, rehearsal: 16; validation: 24 | 8 / 16 | 0.0001 · 15 · 1 / 4 | `balanced_behavior_then_lower_validation_loss` | 210 / 84 | Accepted |
| Expanded locality BF16 (`qwen38_expanded_locality_bf16`) | Qwen/Qwen3.8-27B | Not run; [registered recipe](configs/experiments/qwen38_expanded_locality_bf16.toml) | — | — | — | — | Deferred; not run |
| Expanded locality QLoRA (`qwen38_expanded_locality_qlora`) | Qwen/Qwen3.8-27B | Not run; [registered recipe](configs/experiments/qwen38_expanded_locality_qlora.toml) | — | — | — | — | Deferred; not run |
<!-- results:runs:end -->

### Architecture and data flow

[`pipeline.py`](src/training_facts_into_llms/pipeline.py) is the readable training
phase wrapper. The CLI selects a workflow; focused modules validate its inputs,
perform its work, and write documented outputs. Results presentation reads
admitted evidence separately from model execution.

```mermaid
flowchart TD
    CLI["training-facts-into-llms CLI"] --> KIND{"Selected command"}
    KIND -->|"bare / experiments"| DISC["Help, list, or sanitized preset description"]
    KIND -->|"results build / check"| EVIDENCE["Verify manifests and public evaluation hashes"]
    EVIDENCE --> VIEWS["Derive README tables, charts, and explorer data"]
    VIEWS --> PAPERS["Derive combined inventory and active-paper tables, examples, figures"]
    PAPERS --> RENDER{"Build or check"}
    RENDER -->|"build"| SITE["Write derived views and stage static site"]
    RENDER -->|"check"| COMPARE["Compare expected views without tracked edits"]
    KIND -->|"runtime prepare"| RCFG["Resolve preset + public operational config"]
    RCFG --> RLOG["Create JSONL; synchronize declared optional dependencies or record no-op"]
    KIND -->|"preflight"| PCFG["Resolve settings; verify tracked scorer"]
    PCFG --> PCHECK["Create JSONL; validate data, hardware, identity, and LoRA on fresh base"]
    PCHECK --> PRELEASE["Release model; no generation or training"]
    KIND -->|"run"| GATE["Resolve settings; enforce clean synchronized public main; verify scorer"]
    GATE --> DATA["Validate hash-bound data; create JSONL and record full data"]
    DATA --> BASE["Load untouched base; evaluate baseline; audit replay/control requirements"]
    BASE --> TRAIN["Train audited language LoRA and select checkpoint"]
    TRAIN --> TUNED["Evaluate selected adapter; decide acceptance"]
    TUNED --> SAVE["Save local adapter and JSON/Markdown report"]
    SAVE --> MODE{"Upload mode and eligibility"}
    MODE -->|"local"| LOCAL["Keep local; no publication credential or write"]
    MODE -->|"eligible"| HUB["Release; stage, upload, verify bytes and anonymous smoke; reconcile Collection"]
    KIND -->|"evaluate"| EVAL["Validate adapter; log and evaluate; write standalone report pair"]
    KIND -->|"chat"| CHAT["Select and validate adapter; log conversation; release model"]
    KIND -->|"publish-existing"| HIST["Log and stage/audit or publish reviewed historical archive"]
    KIND -->|"publish-completed"| COMPLETE["Local upload → anonymous GPU verify → local finalize"]
    KIND -->|"publish-docs"| DOCS["Stage registered documents; optionally publish and verify exact document/object revisions"]
```

Exact validation, logger, failure, and cleanup boundaries are documented in
[the security guide](docs/security-and-publication.md). Chat remains exploratory
and never changes acceptance.

### What happens during a run

`run --experiment ID --upload off` executes these phases of
[`pipeline.py`](src/training_facts_into_llms/pipeline.py) in order. A failure
stops the run at its documented boundary.

1. Resolve the reviewed preset and any typed overrides into one configuration.
   Qwen3.8 rejects inline `--upload on` and `--upload if-accepted` here.
2. Enforce the Git gate:
   - branch `main` and a clean worktree
   - `HEAD` equal to a freshly fetched `origin/main`
   - all required paths public
   - an optional `.env` that is ignored and has mode `0600`
3. Import the tracked scoring plugin only after the gate, and verify its source
   hash.
4. Validate every hash-bound data split. Then create the timestamped JSONL
   logger and log every validated row in full.
5. Load the untouched pinned base and processor. Generate baseline answers for
   the final suite with greedy, batch-one decoding and thinking disabled.
   Recipes that declare it also audit the base's non-target knowledge before
   any optimizer step.
6. Attach LoRA and audit the target modules and the trainable-parameter count.
   Train with TRL `SFTTrainer`, logging metrics to JSONL and
   [Trackio](https://github.com/gradio-app/trackio).
7. Select a checkpoint with the preset's selection policy.
8. Evaluate the selected adapter on the same final suite, and apply the
   acceptance policy against the baseline.
9. Save the adapter and the JSON/Markdown report. The report stays untracked
   until reviewed.
10. Apply the upload mode. `off` performs no Hub write. Eligible `on` and
    `if-accepted` runs stage, upload, and verify.
11. Flush the logs and release the model. This also happens after failures.

## Features and technologies

| Capability | Implementation |
| --- | --- |
| Registered experiments and reproducible environments | Typed TOML presets, Python, [uv](https://docs.astral.sh/uv/guides/projects/), and a frozen lockfile. |
| Parameter-efficient supervised training | [PyTorch](https://pytorch.org/docs/stable/index.html), [Transformers](https://huggingface.co/docs/transformers/en/chat_templating), [PEFT LoRA](https://github.com/huggingface/peft/blob/a5526d27a9d47d1e8264d5e1b1f96c0fdc79464e/docs/source/package_reference/lora.md), and [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer). |
| Auditable evaluation and selection | Baseline/tuned outputs, tracked scoring plugins, hash-bound evidence, and explicit acceptance policies. |
| Reproducible public views | Offline generation, [Matplotlib](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html) SVG charts, and static HTML/CSS/JavaScript on [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages). |
| Operational inspection and adapters | Complete timestamped JSONL, [Trackio](https://github.com/gradio-app/trackio), standalone evaluation, interactive chat, and reviewed Hugging Face publication. |
| README overview views | Generated one-image summary card, change-from-base table, same-prompt output matrix with hash-bound ground truth, and run matrix. |
| Automated verification | CPU-only pytest checks, Ruff, and CI before Pages deployment. |

## Use the repository

### Requirements and installation

The checked-in Markdown, figures, and PDFs can be read without Python. To use
the commands, install Git, Python 3.12, and the reviewed
[`uv` 0.11.27](https://docs.astral.sh/uv/getting-started/installation/) release:

```bash
# Linux or macOS; use the linked official PowerShell installer on Windows.
curl -LsSf https://astral.sh/uv/0.11.27/install.sh | sh
source "$HOME/.local/bin/env"
git clone https://github.com/BurnyCoder/training-facts-into-llms.git
cd training-facts-into-llms
uv --version
uv python install 3.12
uv lock --check
uv sync --frozen
```

Frozen sync creates the repository-local `.venv` from `uv.lock`; activation is
unnecessary. It installs the development tools, including plotting. Optional
CUDA-source dependencies are prepared only by `runtime prepare` for a reviewed
experiment.

Start with CPU-safe discovery and verification:

```bash
uv run --frozen training-facts-into-llms
uv run --frozen training-facts-into-llms experiments list
uv run --frozen training-facts-into-llms experiments describe --experiment minimal_pair_primary
uv run --frozen training-facts-into-llms results check
uv run --frozen ruff check .
uv run --frozen pytest -s
```

Discovery and results commands do not load models. Developer checks are
CPU-only; local commands still inherit the caller's environment, so clear
exported credentials first. CI uses no repository secrets for these checks.
Pages deployment has separate job-scoped deployment permissions.

Model-loading commands require NVIDIA CUDA and the pinned model/processor via
network access or an existing cache. Reviewed recipes, standalone evaluation,
and chat require BF16; supported historical customizations may use `fp16` or
`fp32`, subject to preflight. Eligible model publication requires BF16-capable
CUDA for anonymous verification. Follow [the exact Qwen3.8 paid-host guide](docs/qwen38-runpod.md)
for its additional GPU, disk, kernel, budget, stop-guard, cache/tmux, retrieval,
and deletion requirements.

### Rebuild the public results

```bash
uv run --frozen training-facts-into-llms results build
uv run --frozen training-facts-into-llms results check
```

This regenerates marked README content, the combined experiment inventory,
active-paper data and figures, explorer data, and a local static-site bundle
from admitted evidence. Paper PDF compilation is separate. The explorer offers
study/recipe selection, full-output search,
loss histories, and source links. Exact inputs, generated paths, local preview,
and exit behavior belong to
[the results-generation instructions](docs/reproducing-experiments.md#rebuild-and-inspect-public-results).

### Optional local configuration

`.env` is optional and unnecessary for results generation. For operational
paths, a public namespace, or an explicitly authorized Hub upload:

```bash
cp .env.example .env
chmod 600 .env
```

Recognized names are `HF_TOKEN`, `HF_NAMESPACE`, `ARTIFACT_DIR`, `LOG_DIR`,
`REPORT_DIR`, `TRACKIO_DIR`, and `TRACKIO_PROJECT`. Normal configuration reads
only public settings; an eligible upload boundary alone may resolve the token
from the ignored file. Never export or source it, pass it as a CLI argument,
enable shell tracing around it, or commit it. Scientific settings live in
reviewed TOML, not `.env`; operational and data paths must stay in the repository.
See [credential and artifact rules](docs/security-and-publication.md).

### Run one registered recipe

```bash
uv run --frozen training-facts-into-llms experiments describe --experiment ID
uv run --frozen training-facts-into-llms runtime prepare --experiment ID
uv run --frozen training-facts-into-llms preflight --experiment ID
uv run --frozen training-facts-into-llms run --experiment ID --upload off
```

Choose an authorized reviewed ID from the registry. Historical dependency
preparation records a no-op; Qwen3.8 prepares its declared `cuda-kernels` group.
Preflight inspects a fresh model without generation or training. A real run
requires clean `main`, local `HEAD` equal to freshly fetched `origin/main`, and
matching public source. Each invocation starts from the untouched pinned base
and creates new evidence; it never resumes or overwrites an original attempt.

For Qwen3.8, the execution scope remains the completed `qwen38_minimal_bf16`
recipe; expanded BF16 and QLoRA remain deferred. Inline `--upload on` and
`--upload if-accepted` are rejected before its Git gate, logger, or model load.
[The runner guide](docs/reproducing-experiments.md) owns presets, typed
`--config`/`--set` overrides, custom names and data, and scoring plugins.
[The RunPod guide](docs/qwen38-runpod.md) owns the paid-host procedure.

### Evaluate or chat with an adapter

```bash
uv run --frozen training-facts-into-llms evaluate \
  --adapter BurnyCoder/qwen3.5-0.8b-atemokoloporos-semantic-specificity \
  --checkpoint 42
uv run --frozen training-facts-into-llms chat \
  --adapter BurnyCoder/qwen3.5-0.8b-atemokoloporos-minimal-pair-primary \
  --checkpoint 210
uv run --frozen training-facts-into-llms runtime prepare \
  --experiment qwen38_minimal_bf16
uv run --frozen training-facts-into-llms chat \
  --experiment qwen38_minimal_bf16 \
  --adapter BurnyCoder/qwen3.8-27b-atemokoloporos-20260831t003823434344z-qwen38-minimal-bf16-59f2f6ff \
  --adapter-revision dd0ded7bbb5231f204deff9acc63089f4bb5178d
```

Standalone evaluation accepts a contained local adapter or public Hub ID and
writes descriptive new output. Chat without `--adapter` requires an explicit
choice among compatible local adapters; a fresh clone normally has none.
Omitting `--experiment` preserves historical Qwen3.5 chat. Experiment-bound chat
is authorized only for `qwen38_minimal_bf16`, with a full immutable revision for
a public adapter and anonymous Hub reads. Commands `/clear`, `/exit`, `/quit`,
and EOF manage a session. Chat never trains, scores, publishes, or changes
acceptance.

Complete submitted history and responses are logged to terminal and ignored
JSONL. Never enter credentials, private documents, or personal data. Adapter
selection and logging details belong to
[the interactive guide](docs/interactive-inference.md). The completed exploratory
Qwen3.8 check has its own [sanitized receipt](reports/qwen38/chat-verification.json).

### Build the active paper editions

The paper PDFs linked above are checked in. The corrected historical edition
has a separate source and PDF; the original is preserved. Rebuild active
editions only when their inputs change, using `make`, `latexmk`, `pdflatex`,
`bibtex`, and their documented TeX Live packages:

```bash
uv run --frozen training-facts-into-llms results build
make -C papers/qwen35-revised
make -C papers/qwen38-minimal
```

Independent build contracts are in
[`papers/qwen35-revised/README.md`](papers/qwen35-revised/README.md) and
[`papers/qwen38-minimal/README.md`](papers/qwen38-minimal/README.md).
The historical `make -C paper` contract remains in
[`paper/README.md`](paper/README.md); this maintenance edition does not rebuild
or overwrite that original publication.

### Commands and side effects

| Command | Behavior and side effects |
| --- | --- |
| `uv run --frozen training-facts-into-llms` | Prints help and registered IDs; reads no `.env`, data, or model. |
| `uv run --frozen training-facts-into-llms experiments list` | Prints IDs in reviewed order; reads no `.env`, data, or model. |
| `uv run --frozen training-facts-into-llms experiments describe --experiment ID` | Resolves preset and bound data; prints sanitized typed JSON without a logger or model. |
| `uv run --frozen training-facts-into-llms results build` | Verifies public evidence, regenerates README blocks, the combined inventory, active-paper data/figures, charts and explorer data, and stages `artifacts/results-site/`; reads no `.env` and performs no model or publication operation. |
| `uv run --frozen training-facts-into-llms results check` | Verifies evidence and compares generated views without tracked edits; returns nonzero for invalid inputs or stale output. |
| `uv run --frozen training-facts-into-llms publish-docs --edition audit-2026-10-29\|audit-2026-12-05\|audit-2026-12-06 --upload off\|on` | Defaults to local-only document staging. `on` requires reviewed clean synchronized `main`, publishes allowlisted documentation revisions, verifies document bytes and unchanged repository objects, and writes a separate receipt; never loads a model. |
| `uv run --frozen training-facts-into-llms runtime prepare --experiment ID` | Loads public operational config and writes JSONL; historical presets record a dependency no-op, while Qwen3.8 synchronizes the base project plus its declared group. |
| `uv run --frozen training-facts-into-llms preflight --experiment ID [--config PATH] [--set ...]` | Verifies the scorer before logging; validates data, dependencies, and hardware; loads and releases a fresh base for non-generative audits. |
| `uv run --frozen training-facts-into-llms run --experiment ID [--config PATH] [--set ...] [--name LOWERCASE-SLUG] [--upload off\|on\|if-accepted]` | Enforces the source gate, validates/logs data, evaluates baseline, trains/selects, evaluates tuned answers, saves adapter/report, then applies eligible upload mode. |
| `uv run --frozen training-facts-into-llms evaluate --adapter PROJECT_PATH_OR_HUB_ID [--checkpoint N]` | Validates the reference before logging/model loading; evaluates the historical suite and writes ignored JSONL plus an untracked standalone report pair. |
| `uv run --frozen training-facts-into-llms chat [--experiment qwen38_minimal_bf16] [--adapter PATH_OR_PUBLIC_HUB_ID] [--adapter-revision COMMIT] [--checkpoint N]` | Selects and validates an adapter before logging/model loading; writes an exploratory transcript and no tracked report. |
| `uv run --frozen training-facts-into-llms publish-completed upload --experiment qwen38_minimal_bf16 --bundle-root PATH --sha256-manifest PATH --adapter RELATIVE_PATH --report-json RELATIVE_PATH --report-markdown RELATIVE_PATH --upload on` | On clean local `main`, verifies the retrieved bundle and report, uploads the adapter, and emits a sanitized request and digest. |
| `uv run --frozen training-facts-into-llms publish-completed verify --request PATH --request-sha256 PATH` | On clean GPU `main`, anonymously loads/verifies the exact commit, kernel proof, and nonempty generation; emits a receipt and digest. |
| `uv run --frozen training-facts-into-llms publish-completed finalize --request PATH --request-sha256 PATH --verification PATH --verification-sha256 PATH --upload on` | On clean local `main`, checks receipts and public bytes, then uses the local token to reconcile dedicated Collection membership. |
| `uv run --frozen training-facts-into-llms publish-existing --all --upload off` | Maintainer recovery command: logs and stages/audits retained local archive files without a publication credential or external write. A fresh clone lacks these ignored checkpoints. |
| `uv run --frozen training-facts-into-llms publish-existing --all --upload on` | Requires retained checkpoints, local token, CUDA/BF16, and network access; logs, uploads, verifies, and reconciles the historical Collection. |
| `uv run --frozen training-facts-into-llms publish-existing --all --upload on --refresh-evidence` | Maintainer-only evidence-dataset reconciliation; logs a sanitized receipt without model-repository or Collection writes. |

Model workflows log complete prompts, outputs, metrics, and phases at their
documented boundaries. Operational logs, adapters, checkpoints, caches, and
Trackio data remain ignored. New run/standalone reports in the tracked
`reports/` directory remain untracked until reviewed. Exact paths and return
codes belong to [the runner guide](docs/reproducing-experiments.md) and
[the security guide](docs/security-and-publication.md).

## Publication and public archive

Upload mode defaults to `off`. Eligible Qwen3.5 `on` runs archive any normally
completed evaluation; `if-accepted` archives only a passing decision. Eligible
uploads begin automatically after report creation, so choose `off` for local
inspection. Qwen3.8 inline publication is disabled; its reviewed
`publish-completed` workflow separates local credentials from GPU verification.

The later [historical Collection](https://huggingface.co/collections/BurnyCoder/atemokoloporos-qwen35-08b-retained-checkpoints-6a76ff75bbedf556ad3af078)
archives failed/inconclusive adapters without changing their original outcomes.
The [archive receipt](reports/artifact-publication-manifest.json) owns its exact
commits, hashes, verification, and chronology. The accepted Qwen3.8 adapter has
an [immutable public commit](https://huggingface.co/BurnyCoder/qwen3.8-27b-atemokoloporos-20260831t003823434344z-qwen38-minimal-bf16-59f2f6ff/tree/dd0ded7bbb5231f204deff9acc63089f4bb5178d)
and a [dedicated Collection](https://huggingface.co/collections/BurnyCoder/atemokoloporos-qwen38-27b-lora-runs-6a9a0887396e1e6bc97778c6).
Collection membership is mutable; dated observations and anonymous verification
qualifications are recorded in
[the additive audit](reports/qwen38/CLAIMS_AND_SOURCES.md). Publication and
recovery procedures belong to [the security guide](docs/security-and-publication.md).

Three separate documentation editions extend the Hub cards:
- `audit-2026-10-29` adds the instruction audit, combined experiment summary,
  provenance note, and corrected paper PDFs.
- `audit-2026-12-05` adds the
  [independent audit](reports/reviews/2026-12-05-independent-audit.md), the
  regenerated summary and instruction audit, the rebuilt PDFs, and a generated
  audit summary in each README addendum.
- `audit-2026-12-06` republishes only the independent audit, after a correction
  to its count of failed and interrupted historical attempts. It adds no PDF
  and leaves `.gitattributes` unchanged.

Each `publish-docs` edition updates only its registered documentation paths,
README addenda, and the exact Git LFS metadata required by its new PDFs, if any. Original adapter
commits and scientific outcomes remain unchanged;
the [security guide](docs/security-and-publication.md#documentation-edition-publication)
owns staging, verification, retry behavior, and the new receipt boundary.

## Next steps

This open work is ordered by how much it would strengthen the evidence. Any new
model run needs explicit authorization, a reviewed preset, and a new evidence
identity. Nothing here changes existing outcomes.

- [ ] Write a standalone preregistration before any new run, with hypotheses, a
  primary metric, and falsification criteria. The
  [instruction audit](reports/INSTRUCTION_AUDIT.md) records this gap as
  unresolved.
- [ ] Replicate `qwen38_minimal_bf16` across seeds to measure run-to-run
  variance and report seed-level intervals. The accepted result rests on one run.
- [ ] Add a random-control run, for example the same recipe teaching an
  unrelated invented fact. This would separate fact-specific effects from
  generic fine-tuning effects. The instruction audit lists random controls as
  excluded from the current scope.
- [ ] Ablate the contrast rows and the rehearsal rows of the minimal recipe one
  at a time, to test their causal contribution. Current recipe comparisons are
  observational.
- [ ] Build a fresh, untouched holdout suite. The current final suite informed
  later recipe design.
- [ ] Add cue-free near-name prompts and abstention-cued recall prompts, plus
  near-names stratified by edit distance from the nearest trained contrast name.
  This would test the cue confound and the dense-neighbourhood limitation that
  the [independent review](reports/reviews/2026-12-05-independent-audit.md)
  identifies.
- [ ] Score an in-context baseline (the fact in a system prompt, or
  [IKE](https://aclanthology.org/2023.emnlp-main.296/)) on the same suite and
  policy.
- [ ] Final-evaluate every tied Qwen3.8 checkpoint, not only the loss
  tie-break winner.
- [ ] Before any QLoRA run, generate the baseline after k-bit preparation so
  that baseline and tuned outputs share one numerical base (review item m3).
- [ ] Decide whether to run the registered but deferred Qwen3.8 rungs,
  `qwen38_expanded_locality_bf16` and `qwen38_expanded_locality_qlora`. They are
  not authorized ([AGENTS.md](AGENTS.md)).
- [ ] Resolve the permission question for the copied upstream prefix fragments
  ([third-party provenance](docs/third-party-provenance.md)).
- [ ] Show the one-image summary and the per-prompt ground truth in the
  [interactive explorer](https://burnycoder.github.io/training-facts-into-llms/).
  `site/results.json` already carries `final_suite`.

## Documentation and evidence map

| Path | Ownership |
| --- | --- |
| [`docs/reproducing-experiments.md`](docs/reproducing-experiments.md) | Registry, commands, overrides, scoring plugins, outputs, and offline results generation. |
| [`docs/training-strategy.md`](docs/training-strategy.md) | Methodology, data design, selection formulas, and scientific interpretation. |
| [`docs/qwen38-runpod.md`](docs/qwen38-runpod.md) | Exact paid-host, budget, cache/tmux, execution, retrieval, and cleanup procedure. |
| [`docs/interactive-inference.md`](docs/interactive-inference.md) | Adapter discovery, conversation behavior, logging, and privacy. |
| [`docs/security-and-publication.md`](docs/security-and-publication.md) | Credentials, Git gate, uploads, archive recovery, and Pages publication boundary. |
| [`reports/manifest.json`](reports/manifest.json) | Immutable historical outcomes and bound evaluation hashes. |
| [`reports/EXPERIMENTS.md`](reports/EXPERIMENTS.md) | Reconciled retrospective, sources, limitations, and per-experiment links. |
| [`reports/ALL_EXPERIMENTS.md`](reports/ALL_EXPERIMENTS.md) | Generated cross-study inventory, terminology, methods, measured outcomes, and unavailable quantities. |
| [`reports/INSTRUCTION_AUDIT.md`](reports/INSTRUCTION_AUDIT.md) | Checklist status, repairs, exclusions, preregistration gap, and release checks. |
| [`reports/reviews/`](reports/reviews/README.md) | Dated independent reviews with generated verification blocks and the generated Hub-card addendum. |
| [`docs/third-party-provenance.md`](docs/third-party-provenance.md) | Third-party attribution and unresolved license compatibility for upstream prefix fragments. |
| [`reports/qwen38/manifest.json`](reports/qwen38/manifest.json) | Separate Qwen3.8 result and bound evidence/publication authority. |
| [`reports/qwen38/CLAIMS_AND_SOURCES.md`](reports/qwen38/CLAIMS_AND_SOURCES.md) | Additive factual corrections, primary sources, and dated public-state observations. |
| [`reports/qwen38/chat-verification.json`](reports/qwen38/chat-verification.json) | Sanitized exploratory chat receipt; acceptance remains unchanged. |
| [`reports/qwen38/EXPERIMENTS.md`](reports/qwen38/EXPERIMENTS.md) and [`reports/qwen38/README.md`](reports/qwen38/README.md) | Original bound narrative/index; read legacy wording with the additive audit. |
| [`AGENTS.md`](AGENTS.md) | Maintainer and agent change-control invariants. |

## Primary sources

- [LoRA, arXiv v2](https://arxiv.org/abs/2106.09685v2).
- [Locating and Editing Factual Associations in GPT (ROME), NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/6f1d43d5a82a37e89b0665b33bf3a182-Abstract-Conference.html).
- [Model Editing by Standard Fine-Tuning](https://aclanthology.org/2024.findings-acl.352/).
- [Counterfactually-Augmented Data](https://arxiv.org/abs/1909.12434).
- [Qwen3.5-0.8B pinned model card](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/README.md).
- [Qwen3.8-27B pinned model card](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/README.md).
- [Qwen3.8 immutable release log](https://github.com/QwenLM/Qwen3.8/blob/2ea10dc725823bf7c3e21ce8557cbe15245132ae/README.md#L46-L50).
- [Hugging Face Hub uploads](https://huggingface.co/docs/huggingface_hub/guides/upload).

## License

Project-authored material is licensed under [Apache-2.0](LICENSE). Base models
and dependencies retain their respective licenses. Permission for copied
upstream prefix fragments remains unresolved; the
[third-party provenance note](docs/third-party-provenance.md) identifies the
source and the limits of the licensing review.
