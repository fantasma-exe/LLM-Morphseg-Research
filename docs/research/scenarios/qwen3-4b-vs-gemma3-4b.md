# Qwen3-4B versus Gemma3-4B on the 18-language OOV task

Status: descriptive comparison verified from run artifacts on 2026-12-27; the effect of model family is not isolated.

## Question and evidence

Does a different model family and tokenizer change performance on the same 18-language root-disjoint task? The main comparison uses the three-epoch Qwen3-4B baseline `2026-12-16/19-28-38_multilang-18-root` and the corrected three-epoch Gemma3-4B run `2026-12-25/14-09-29_multilang-18-root`. Their configured train/validation/test paths and LoRA `r=16`, `alpha=32`, `dropout=0.05`, and learning rate `1e-4` match. Their 18 test files contain the same multisets of `(word, target)` pairs after NFC normalization (95,309 examples total); record order differs.

All run IDs are relative to `cluster_results/LLM-Morphseg-Research/outputs/`. The source of each score is `run_info.json`; use `train/.hydra/config.yaml`, `test/.hydra/config.yaml`, and `test/test_*_full.json` to inspect the protocol and predictions. The old Gemma run `2026-12-24/16-03-58_multilang-18-root` had unreliable model-loading/interpretation results and is excluded.

| Run | Epochs | Macro Word Accuracy | Macro Morpheme F1 | Macro Hallucination Rate |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B, primary baseline | 3 | 72.83% | 78.23% | 0.49% |
| Gemma3-4B, corrected | 3 | 71.13% | 76.56% | 0.45% |
| Gemma minus Qwen | — | −1.70 pp | −1.67 pp | −0.04 pp |

Gemma is lower in Word Accuracy for 15 of 18 languages. The largest observed gaps are `dan` −6.59 pp (only 91 test examples) and `fra` −4.62 pp. Small positive differences occur for `slv` +0.55 pp, `evn` +0.40 pp, and `mal` +0.36 pp. The later six-epoch Qwen run reports 71.60% Word Accuracy and 77.20% F1, but differs in training duration and should not replace the three-epoch baseline in the primary table.

## Interpretation and limits

Both models reach approximately 71–73% Macro Word Accuracy; the observed Qwen advantage is 1.70 pp on the main three-epoch comparison. This is a comparison of **runs**, not a controlled estimate of architecture or tokenizer effects. The Qwen run used `v1_chatml` and different retry-generation settings; Gemma used `v2_nfc`, `attn_implementation=eager`, and Gemma-specific LoRA exclusions. Same example multisets do not remove those confounders. Both train logs report `[SAMPLER] None`, despite the ineffective temperature-sampler override in their saved configs.

The corrected Gemma plot under `plots/gemma3_test_fixed/` still carries the default Qwen3-4B title from `analyzers/plot.py`; identify the model from `run_info.json`, not the plot title. A cleaner family comparison would first align normalization and retry generation, then rerun or re-evaluate under a matched protocol. Mechanistic findings are documented separately in [Qwen](qwen3-4b-language-code-mechanism.md) and [Gemma](gemma3-4b-language-code-mechanism.md).

The intervention results also differ: Qwen's selected tag heads reduce boundary changes from 99% to 85% under ablation, whereas Gemma's selected tag heads reduce them from 97% to 51%. In the sampled native-language ablations, `slv` retains its STEM tagset after the Qwen six-head intervention but usually switches to ROOT after the Gemma five-head intervention. The Qwen analysis used older scripts with fixed head lists; Gemma used automatic selection, so these differences should not be interpreted as a controlled architectural comparison.
