# Held-out language-code swaps on Qwen3-4B

**Status** – Collector and Slurm launcher prepared for run `140809`. Model inference is pending.

## Question

With the word and prompt template fixed, how often does substituting a different language code change the morpheme boundaries, the tags, or the validity of the answer? When the same written form has two reference analyses, does the substituted code shift the prediction toward the corresponding reference? Use held-out examples to test which components mediate a reproducible shift.

The [code-presence experiment](qwen3-4b-language-code-effect.md) measured adding or removing the entire line. The [earlier mechanism study](qwen3-4b-language-code-mechanism.md) found patching and ablation effects on selected pairs. It provides candidate components for the held-out test.

## Language pairs

Generate both directions in every pair. For example, test Russian words with `rus` and `bel`, and Belarusian words with `bel` and `rus`.

| Pair | Role | Shared spellings with a unique reference per language | Shared spellings with different reference boundaries |
| --- | --- | ---: | ---: |
| `rus ↔ bel` | Primary comparison for the project. Shared Cyrillic script and substantial overlap in the observed tag inventories. | 14 | 2 |
| `ces ↔ pol` | Shared Latin script and the same observed tag inventory. | 54 | 18 |
| `eng ↔ fra` | Shared Latin script and the same observed tag inventory. | 105 | 36 |
| `hin ↔ mar` | Non-European comparison with shared Devanagari script. The observed tag inventories overlap and Marathi also has `INTERFIX`. | 128 | 7 |

The counts are from an inventory of the saved `multi18-roots/1` test references, joining on the exact NFC spelling and requiring one distinct reference in each language. Eligibility should be checked again when building the manifest. In particular, the Russian–Belarusian comparison gets its main coverage from ordinary test words because only two shared spellings have different reference boundaries.

## Build the inputs

Use the Base model and both best SFT checkpoints from run `140809`. Use identical words and inference prompts across the three sets of weights. Keep the first greedy response line, no retries, and the experiment's NFC normalization and scorer.

1. **Ordinary OOV words.** Before inspecting predictions, draw up to 150 distinct NFC words per source language from the root-disjoint test set with seed 42. Sample proportionally by length band and by whether the reference has multiple morphemes. Exclude spellings with multiple distinct references within one language or a reference that fails the scorer's validity checks, and record the exclusions. Each selected word supplies one paired observation for the native-code versus other-code contrast in its direction. Save the sampling manifest and retain every attempted observation in the audit, including identical and invalid outputs.
2. **Shared spellings with two references.** Join the two languages by NFC spelling and keep the two reference segmentations. Include the eligible cases with different boundaries or different tags, plus shared spellings with the same reference as controls. Review the saved references for annotation inconsistencies when interpreting the directional metrics. Keep separate denominators for this set and the ordinary-word sample. An example may appear in both samples, so the collector reuses identical prompts and deduplicates the patching pool.
3. **Discovery and confirmation assignment.** Assign words to discovery or confirmation before examining generations. Keep all occurrences of the same NFC spelling together across languages, prompt variants, and sample sets. The source test text supplies row numbers and references. Grouping by annotated root would require separate root IDs. Select components using discovery words and keep the confirmation words for the fixed interventions.

Use four prompt variants for the same input. Preserve the word, its spaced rendering, system instruction, chat template, and answer prefix.

| Variant | What it tests |
| --- | --- |
| Native language code | Reference condition for the source language. |
| Other language code from the pair | Effect of substituting the field value while retaining the line. |
| Neutral value matched in token length where possible | Effect of keeping the line without either language code. Record the neutral value and actual tokenization. |
| Line omitted | Effect of removing the field, including the layout change. |

Use the literal code representation from the dataset and inspect the token IDs of the full templated prompt. Keep unaligned prompts in the behavioral audit. For activation patching, use a native/other-code pair with matching token positions and differences confined to the code span.

## Behavioral metrics

The primary contrast is native code versus the other language's code for the same word. Report counts and rates by swap direction and checkpoint. Neutral and omitted prompts provide the corresponding control contrasts.

- **Format and reconstruction.** Report each failure rate per condition and the number of pairs in which both outputs are valid. A valid answer has the expected syntax and reconstructs the NFC input word.
- **Boundaries and tags.** Among pairs with two valid answers, count identical analyses, a tag change with identical boundaries, and a boundary change. Compare boundary offsets in the reconstructed word and compare tag labels on identical spans. Within the boundary-change group, report whether a tag also changed on a shared span. Include the invalid-pair count so these outcomes account for all attempted pairs. Report the change rates over all attempted pairs and also conditional on both outputs being valid, with both denominators shown.
- **Accuracy against the source reference.** For each prompt, report exact word accuracy and unlabeled word accuracy using the current scorer. Report how many words move from correct to incorrect and from incorrect to correct after the code swap. These metrics use the source-language reference in both prompt conditions.
- **Directional agreement on shared spellings.** For a word with two different references, count whether each coded prompt matches its corresponding reference, the other reference, or neither. Use boundary-only and exact matches separately. Also report the joint switch rate, where each code produces its own reference. For different tags on identical reference spans, score the tag on those spans.

Save the dataset row identifiers, normalized word, source and alternative codes, checkpoint, sampling and holdout assignments, references, prompt/token IDs, raw and parsed answers, and outcome classification. This preserves the denominator and lets the same generated results feed the patching selection.

## Select examples for activation patching

Use valid, reconstructing answers in both coded conditions and a shared generated prefix up to the first token that distinguishes the two continuations. Confirm that the token contrast represents the annotated decision in the parsed answers. A first token difference can reflect tokenization, so verify the continuation and its alignment with the boundary or tag before using it as the logit target.

| Benchmark | Select from the behavioral audit |
| --- | --- |
| Boundary decision | The answers segment the word differently and the first interpretable divergence is a boundary choice. Prioritize shared spellings whose responses follow their two references and pairs with the same observed tag inventory. Keep mixed cases identifiable for separate analysis. |
| Tag decision | The answers have identical boundaries throughout and differ in a tag on the same span. Target the first differing tag. Include all observed tag transitions with sufficient support. `ROOT ↔ STEM` is one possible transition. |

For discovery, balance selected examples across available swap directions and report how many pass each eligibility step. Keep the Russian–Belarusian pairs visible in the results if they have sparse coverage. Use unfiltered ordinary words for the behavioral rates and avoid pooling the two-reference pilot into those rates.

## Planned interventions

1. **Localize the effect.** Transfer the activation from the native-code run into the other-code run at the same aligned position within the same checkpoint. Scan the residual stream at block outputs by layer and position, then inspect attention and MLP outputs and candidate head outputs. Use the common answer prefix and measure recovery of the logit difference between the two continuation tokens. Record the raw clean, swapped, and patched gaps alongside the normalized recovery score. For shared spellings, fixed reference continuations can also be scored on Base with teacher forcing when valid free-generation pairs are sparse.
2. **Confirm on held-out words.** Freeze the discovered positions and components before confirmation. Verify recovery in free generation as well as the local logit result. Describe attention to the code position for candidate heads and use interventions to assess their role. Compare targeted ablation with layer-matched random heads. Measure both the effect of swapping the code and the quality of ordinary segmentation with the native code.

The [counterfactual collector](../../../analyzers/collect_counterfactuals.py) exposes this configuration through its `held-out` command. It verifies the selected languages' test rows against the saved Base outputs and resolves the best SFT checkpoints from the original run metadata. The [patching script](../../../analyzers/run_patching.py) and [ablation script](../../../analyzers/run_ablation.py) provide the intervention code. Before running those stages, adapt their legacy run routing and benchmark filters to use the exported eligibility decisions and discovery/confirmation assignments. Keep the earlier head sets as fixed candidates when testing whether their effects transfer.

## Cluster launcher and outputs

Submit the collection on the cluster from the project root.

```bash
sbatch scripts/run/multi18_language_code_counterfactuals.sh
```

The [launcher](../../../scripts/run/multi18_language_code_counterfactuals.sh) writes to `outputs/2026-12-31/18-21-42_multi18-language-code_140809/interp/held_out_code_swaps_<job_id>/`. It writes one `manifest.json` shared by all three checkpoints. Each checkpoint directory contains `behavioral_audit.json`, `behavior_summary.json`, `patching_discovery.json`, and `patching_confirmation.json`. The discovery and confirmation files hold candidates and their exact aligned token IDs. For a reference-only review, pass `--manifest-only` to the collector with a new `--out-dir`.
