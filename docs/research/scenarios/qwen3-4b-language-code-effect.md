# Language-code effect on Qwen3-4B multi18

**Status** – Slurm job `140809` completed. Both training stages and all six test evaluations were verified against the copied artifacts.

**Main finding** – The language-code line raised macro exact word accuracy by **13.61 percentage points** after SFT with the line in the training prompt. The same test-time change yielded **+0.04 pp** after SFT without the line and **−0.25 pp** on Base. With the same prompt convention at train and test, the coded setup scored **71.61%** and the uncoded setup scored **68.12%**.

## Research question

Does an explicit language code in the inference prompt improve root-disjoint morphological segmentation? Does that effect change after supervised fine-tuning (SFT) with or without an explicit code? Measure exact segmentation and boundaries without tags to see where any change occurs. The earlier [multi18 baseline](qwen3-4b-multi18-baseline.md) and [language-code mechanism study](qwen3-4b-language-code-mechanism.md) provide historical context.

## Protocol

The [Slurm launcher](../../../scripts/run/multi18_language_code.sh) runs two Qwen3-4B LoRA trainings and six evaluations in one job. The prompts differ only by the `Language: {lang}` line. Both SFT runs use the same model and root-disjoint `multi18-roots/1` split, three epochs, and temperature sampling with alpha 0.5, replacement, and seed 42. Each epoch draws as many samples as there are rows in the training split. Validation and test score the first greedy generation with Unicode NFC normalization and the current scorer.

| Weights | Test prompt with code | Test prompt without code |
| --- | --- | --- |
| Base Qwen3-4B | `test/base/with_code/` | `test/base/without_code/` |
| SFT with code | `test/sft_with_code/with_code/` | `test/sft_with_code/without_code/` |
| SFT without code | `test/sft_without_code/with_code/` | `test/sft_without_code/without_code/` |

Each SFT row uses one checkpoint selected by greedy validation macro word accuracy. Training directories are `train/with_code/` and `train/without_code/`. The two prompts in each test row evaluate the same weights on the same examples.

## Implementation and artifacts

The launcher and scorer are in `main` at commits `9279833` and `efaf7de`. Local checks covered composition of all eight Hydra configurations, checkpoint routing with dummy checkpoints, and matched sampler draws on synthetic labels.

| Run reference | Value |
| --- | --- |
| Slurm job ID | `140809` |
| Cluster run directory | `/userspace/fat/LLM-Morphseg-Research/outputs/2026-12-31/18-21-42_multi18-language-code_140809/` |
| Local artifact directory | `cluster_results/LLM-Morphseg-Research/outputs/2026-12-31/18-21-42_multi18-language-code_140809/` in the main checkout |
| Plots | [Six dashboards and per-condition plots](../../../plots/qwen3-4b_multi18_language_code_140809/) |

All six test cells have the same **95,309 rows** across 18 languages. The language, word, and reference matched in order, including 23 repeated rows. The two training stages used the same 4,798 validation rows and logged the same sampler settings and 377,170 draws per epoch. Hydra configs and test logs confirm first-pass greedy decoding, Base with no checkpoint, and the same checkpoint in each SFT prompt pair. Both selected checkpoints were from the second epoch (`epoch=01`), with validation macro word accuracy of 70.69% with code and 66.61% without code.

## Test results

Metrics are unweighted means over languages, in percent. Exact word accuracy requires the full segmentation with tags. Unlabeled word accuracy requires the full sequence of morpheme boundaries. The scorer counts format and reconstruction failures separately. Each test cell's `run_info.json` contains the full per-language metrics.

| Weights | Test code | Exact word acc. | Unlabeled word acc. | Labeled morpheme F1 | Unlabeled morpheme F1 | Format failures | Reconstruction failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Absent | 0.27 | 9.54 | 0.26 | 10.54 | 4.300 | 48.44 |
| Base | Present | 0.02 | 9.40 | 0.05 | 10.30 | 3.511 | 46.95 |
| SFT with code | Absent | 58.00 | 64.65 | 67.40 | 70.70 | 0.001 | 0.51 |
| SFT with code | Present | **71.61** | **72.14** | **77.03** | **77.44** | 0.001 | 0.64 |
| SFT without code | Absent | 68.12 | 69.71 | 74.37 | 75.28 | 0.002 | 0.48 |
| SFT without code | Present | 68.16 | 69.62 | 74.39 | 75.22 | 0.002 | 0.66 |

The following differences use the unrounded metrics. Positive values mean that the code increased the metric, including for the two failure rates.

| Weights | Δ exact word acc. | Δ unlabeled word acc. | Δ labeled F1 | Δ unlabeled F1 | Δ format failures | Δ reconstruction failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | −0.25 | −0.14 | −0.21 | −0.24 | −0.7888 | −1.49 |
| SFT with code | +13.61 | +7.50 | +9.63 | +6.74 | 0.0000 | +0.13 |
| SFT without code | +0.04 | −0.09 | +0.02 | −0.06 | −0.0003 | +0.18 |

### Per-language effect of adding the code

All differences are in percentage points. Each pair of columns uses the same weights for both inference prompts.

| Language | Test rows | Base exact | Base unlabeled | SFT with code exact | SFT with code unlabeled | SFT without code exact | SFT without code unlabeled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bel | 6,611 | 0.00 | −0.06 | +2.16 | +1.91 | −0.21 | −0.18 |
| ces | 8,843 | 0.00 | −1.37 | +15.27 | +3.75 | +0.66 | +0.10 |
| dan | 91 | −2.20 | +3.30 | +5.49 | +6.59 | +1.10 | +1.10 |
| eng | 13,671 | −0.33 | +0.69 | +1.39 | +1.29 | +0.07 | −0.13 |
| evn | 745 | 0.00 | −0.40 | +52.35 | +35.44 | −0.94 | −1.21 |
| fra | 3,315 | −0.87 | −0.18 | +4.92 | +4.83 | −0.69 | −1.00 |
| hin | 1,632 | 0.00 | 0.00 | +2.39 | +2.39 | +0.31 | +0.31 |
| hrv | 3,097 | 0.00 | +0.16 | +22.80 | +11.98 | −0.36 | −0.36 |
| ita | 2,156 | 0.00 | −1.86 | +7.65 | +6.49 | 0.00 | 0.00 |
| kan | 6,099 | 0.00 | −0.33 | −0.15 | −0.15 | −0.02 | −0.02 |
| mal | 8,313 | 0.00 | −0.05 | +0.05 | +0.05 | −0.18 | −0.17 |
| mar | 8,286 | 0.00 | −0.12 | +0.21 | +0.21 | −0.22 | −0.22 |
| pol | 14,906 | 0.00 | −0.70 | +11.91 | +2.78 | −0.13 | −0.18 |
| rus | 12,720 | 0.00 | +0.13 | +1.20 | +1.10 | −0.04 | −0.02 |
| sah | 1,233 | 0.00 | −0.08 | +33.66 | +8.60 | −1.54 | −1.70 |
| slv | 362 | 0.00 | +1.10 | +35.08 | +19.06 | +4.70 | +3.87 |
| swe | 1,360 | −1.10 | −0.88 | +18.82 | +17.50 | −1.32 | −1.03 |
| xal | 1,869 | 0.00 | −1.87 | +29.80 | +11.13 | −0.48 | −0.86 |

## Interpretation

- **The test-time benefit depends on how the model was fine-tuned.** Adding the code raises exact accuracy in 17 of 18 languages after SFT with code, with a small drop in `kan` (−0.15 pp). The test-time exact-accuracy effect differs by 13.57 pp between the two SFT variants. When inference must omit the field, SFT without code scores 68.12%, 10.12 pp above the coded SFT checkpoint evaluated with the line removed. The matched coded setup gains 3.49 pp over the matched uncoded setup.
- **The gain includes both boundaries and annotation conventions.** The seven languages with gold `STEM` tags account for 82% of the exact-accuracy gain from adding the line after coded SFT. A post hoc rescore treating `ROOT` and `STEM` as equivalent reduces the gap from 13.61 to 7.97 pp. For Czech `sekera`, adding the code changes `seker:ROOT/a:SUFF` to the reference `seker:STEM/a:SUFF` while preserving the boundary. The +7.50 pp in unlabeled word accuracy shows a gain in complete boundary recovery. For Swedish, unlabeled accuracy rises by 17.50 pp and exact accuracy rises by 18.82 pp.
- **The word form provides usable cues after SFT.** SFT without code reaches 68.12% exact and 69.71% unlabeled accuracy with an uncoded test prompt. Orthography, script, lexical cues, and shared morphological patterns are plausible contributors. The experiment measures task performance and leaves the model's internal representation of language open.

### Evidence before project SFT

The Base checkpoint changes its NFC-normalized first-line output on 75.76% of test rows on average across languages when the code line is added. This establishes prompt sensitivity. Exact and unlabeled accuracy are both slightly lower with the line present. The Base outputs also use tags such as `NOUN` and `NAME`, and roughly half fail to reconstruct the input word.

An offline check found correct full boundaries on 3,859 of 76,590 reference multi-morpheme words without the line and 3,355 with it. These matches are compatible with some morphological information being available before project SFT. For context, a rule that always returns the intact word as one span scores 23.46% macro unlabeled accuracy over the full test set, compared with 9.54% for Base with the line omitted. The rule always reconstructs the word and shows how much credit the full-set metric can give for leaving a word unsplit. The data leave open whether the Base matches reflect language-specific knowledge, generic segmentation patterns, or chance agreement.

## Limits and mechanistic follow-up

This matrix uses one training seed, one temperature sampler setting, and one prompt template. The paired test intervention adds or removes the whole line. The historical baselines used generation retries and an earlier scorer, so absolute differences from those runs combine protocol changes.

The [earlier mechanism study](qwen3-4b-language-code-mechanism.md) found code-swap and head-intervention effects on selected examples from an earlier LoRA checkpoint. It also reported increased attention to the code position after SFT for candidate heads. Those results motivate a held-out test of whether SFT strengthens an existing language-conditioned computation or introduces a task-specific dependency on that field.

The [held-out code-swap scenario](qwen3-4b-held-out-language-code-swaps.md) defines the language pairs, behavioral metrics, and separate boundary and tag benchmarks for patching. A reproducible code-specific effect in Base would support the hypothesis that the behavior draws on a signal already present before project SFT.
