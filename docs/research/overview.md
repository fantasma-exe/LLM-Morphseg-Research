# Research overview

Updated 2027-01-02. This page tracks the research trajectory and next steps. Each research question has its own scenario report. Code and artifact locations are described in [the architecture guide](../architecture.md).

## Question and evaluation

The project studies which parts of morphological segmentation LLMs can learn: predicting morpheme boundaries, predicting tags, generalizing to unseen roots, transferring between languages, and using an explicit language code to select language-specific behavior. The model outputs `morpheme:TAG/morpheme:TAG`; both boundaries and tags contribute to exact word accuracy.

The root-disjoint OOV split is the important generalization setting. Random word splits can share roots between train and test and therefore answer a different, easier question. For multilingual results, report per-language metrics as well as the 18-language macro average. Compare text under Unicode NFC normalization; earlier runs used a different `logic_version`, so their metrics require that caveat.

The language-code experiment uses first-pass greedy predictions for validation and test. The anchored runs below used retries and the earlier scorer, which could award span credit to invalid outputs.

## Active and planned scenarios

| Scenario | Status | Next step |
| --- | --- | --- |
| [Language-code effect on Qwen3-4B multi18](scenarios/qwen3-4b-language-code-effect.md) | Run `140809` verified. Adding the code at test gives +13.61 pp macro exact accuracy after SFT with code, +0.04 pp after SFT without code, and −0.25 pp on Base. | Run held-out code swaps across Base and both SFT checkpoints with a neutral prompt control. |
| Effect of temperature sampling | Planned. Both SFT runs in the current matrix use the same sampler. | Compare alpha 0.5 and 1.0 with the same replacement policy and training budget to measure the effect of language reweighting. |
| [Language-code swaps on held-out words](scenarios/qwen3-4b-held-out-language-code-swaps.md) | Collector and Slurm launcher prepared for four bidirectional language pairs, led by Russian–Belarusian. | Collect the behavioral audit and select separate boundary and tag examples for patching. |
| Larger model on multi18 | Deferred. | Use the new Qwen3-4B results to choose a comparison and check the memory budget. |
| Reruns of earlier scenarios | Deferred. | Identify earlier conclusions that need a controlled rerun under the current pipeline. |

## Research trajectory

| Scenario | What was tried | Current conclusion | Evidence status |
| --- | --- | --- | --- |
| Monolingual LoRA | Fine-tuning an LLM for Russian and Belarusian; random and root-disjoint splits; zero-, one-, and few-shot prompts and LoRA/training variants. Earlier substantial quantitative work used Qwen3-32B. | On random splits, results were reported as comparable with BERT-like approaches; on OOV roots, quality was substantially worse. The prompt and LoRA variants did not produce a qualitative jump. | Owner's retrospective account. Original run configurations and exact metrics have not been recovered here; do not cite a numeric SOTA comparison from this summary. |
| Sequential cross-language transfer | Source-language training followed by target-language fine-tuning for `rus→bel`, `pol→ces`, and `hrv→slv`, compared with target-only training. | Small reported gains, without an improvement commensurate with the extra compute. | Owner's retrospective account; exact comparisons are not yet consolidated. |
| One model for 18 languages | Train with an explicit language code in the prompt on a root-disjoint dataset. Upsampling, sample caps, and temperature sampling were considered for imbalanced training data. | A single model works across all 18 languages, including low-resource ones. Qwen3-4B serves as the multi18 baseline because Qwen3-32B did not fit the available cluster memory for this setup. | Qwen3-4B and Gemma3-4B run artifacts are available in the owner's main checkout. The historical SFT runs used language codes and logged `[SAMPLER] None`. |
| Language-code mechanism | Language-code counterfactuals, activation patching, attention-head selection, and ablation. | Both Qwen3-4B and corrected Gemma3-4B show intervention effects on selected examples, with per-language exceptions and incomplete separation between tag and boundary behavior. | Primary interpretation JSON is available for both models; see the scenario reports below. |

## Anchored multilingual runs

The run IDs below are relative to `cluster_results/LLM-Morphseg-Research/outputs/`. These results are copied from each run's `run_info.json`; inspect `train/.hydra/config.yaml` and `test/.hydra/config.yaml` before making a controlled comparison. `cluster_results/` is ignored by Git and may be absent from a worktree.

| Model | Run ID | Training | Macro word accuracy | Macro morpheme F1 | Interpretation |
| --- | --- | --- | ---: | ---: | --- |
| Qwen3-4B | `2026-12-16/19-28-38_multilang-18-root` | 3 epochs, `v1_chatml` | 72.83% | 78.23% | Original three-epoch multi18 baseline. |
| Qwen3-4B | `2026-12-21/21-42-31_multilang-18-root` | 6 epochs, `v2_nfc` | 71.60% | 77.20% | Longer training did not improve the final macro test result in this run. |
| Gemma3-4B | `2026-12-25/14-09-29_multilang-18-root` | 3 epochs, `v2_nfc` | 71.13% | 76.56% | Corrected Gemma run; test used its best checkpoint. |

The Qwen three- and six-epoch runs also differ in `logic_version`, and the Gemma run differs from Qwen in model-specific and retry-generation settings. Treat the table as observed run results, not an isolated estimate of the effect of epoch count or model family. The [six-epoch per-language validation curves](../../plots/train_6ep_nfc/05_per_lang_curves.png) show heterogeneous trajectories: some languages peak early, while others keep improving late in training. Differences in data exposure are a plausible explanation, not yet a controlled finding.

The earlier Gemma run `2026-12-24/16-03-58_multilang-18-root` is excluded from model comparison because its model-loading and interpretation results were found to be unreliable. It is a **Gemma** run, despite having previously been mistaken for Qwen in discussion. The corrected run's `interp/` directory contains `behavioral_audit.json`, `counterfactual_pairs.json`, `patching_results.json`, `ablation_results.json`, and `base_vs_lora.json`.

## Scenario reports

- [Qwen3-4B baseline on 18 languages](scenarios/qwen3-4b-multi18-baseline.md)
- [Qwen3-4B versus Gemma3-4B](scenarios/qwen3-4b-vs-gemma3-4b.md)
- [Language-code mechanism in Qwen3-4B](scenarios/qwen3-4b-language-code-mechanism.md)
- [Language-code mechanism in Gemma3-4B](scenarios/gemma3-4b-language-code-mechanism.md)

## How to extend this record

Keep this page short. For each research question, write a separate analysis report containing: question and hypothesis; run IDs and effective configurations; comparable metric definitions; a small evidence table; observations; interpretation; alternative explanations and limitations; and the resulting decision or next experiment. `run_info.json` remains the machine-readable source for run status and metrics. Mark claims without preserved artifacts as retrospective, and keep failed or invalid runs visible so they are not reused as evidence.
